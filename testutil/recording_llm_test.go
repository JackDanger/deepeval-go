package testutil_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testutil"
)

func TestRecordingLLMInterfaceSatisfied(t *testing.T) {
	inner := testutil.NewMockLLM("base")
	var _ models.LLM = testutil.NewRecordingLLM(inner, t.TempDir())
}

func TestRecordingLLMReplayMissingFixture(t *testing.T) {
	inner := testutil.NewMockLLM("base").OnDefault("live response")
	dir := t.TempDir()

	// Replay mode (no RECORDING env var) — fixture file doesn't exist yet.
	llm := testutil.NewRecordingLLM(inner, dir)

	_, err := llm.Generate(context.Background(), "some prompt")
	if err == nil {
		t.Fatal("expected error when fixture is missing in replay mode")
	}
	if !strings.Contains(err.Error(), "fixture not found") {
		t.Errorf("error should mention 'fixture not found', got: %v", err)
	}
}

func TestRecordingLLMRecordAndReplay(t *testing.T) {
	dir := t.TempDir()
	prompt := "What is the capital of France?"
	expectedResp := `{"answer":"Paris"}`

	inner := testutil.NewMockLLM("base").On("capital of France", expectedResp)

	// --- Record phase ---
	t.Setenv("RECORDING", "true")
	rec := testutil.NewRecordingLLM(inner, dir)

	resp, err := rec.Generate(context.Background(), prompt)
	if err != nil {
		t.Fatalf("record phase error: %v", err)
	}
	if resp != expectedResp {
		t.Errorf("record resp = %q, want %q", resp, expectedResp)
	}

	// Verify fixture file was created.
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("expected 1 fixture file, got %d entries", len(entries))
	}

	// Verify fixture content.
	data, _ := os.ReadFile(filepath.Join(dir, entries[0].Name()))
	var f struct {
		Prompt   string `json:"prompt"`
		Response string `json:"response"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("fixture JSON invalid: %v", err)
	}
	if f.Response != expectedResp {
		t.Errorf("fixture response = %q", f.Response)
	}

	// --- Replay phase (inner LLM should NOT be called) ---
	t.Setenv("RECORDING", "")
	counter := testutil.NewCountingLLM(inner)
	replay := testutil.NewRecordingLLM(counter, dir)

	resp2, err := replay.Generate(context.Background(), prompt)
	if err != nil {
		t.Fatalf("replay phase error: %v", err)
	}
	if resp2 != expectedResp {
		t.Errorf("replay resp = %q, want %q", resp2, expectedResp)
	}
	// Inner should not have been called during replay.
	if counter.TotalCalls() != 0 {
		t.Errorf("inner LLM was called during replay (calls=%d)", counter.TotalCalls())
	}
}

func TestRecordingLLMName(t *testing.T) {
	inner := testutil.NewMockLLM("gpt-4o")
	llm := testutil.NewRecordingLLM(inner, t.TempDir())
	if llm.Name() != "recording(gpt-4o)" {
		t.Errorf("Name = %q", llm.Name())
	}
}

func TestRecordingLLMSchemaSeparateKey(t *testing.T) {
	dir := t.TempDir()
	inner := testutil.NewMockLLM("base").OnDefault(`{"score":0.9}`)
	prompt := "score this"

	t.Setenv("RECORDING", "true")
	rec := testutil.NewRecordingLLM(inner, dir)

	schema := map[string]any{"type": "object", "properties": map[string]any{"score": map[string]any{"type": "number"}}}
	_, _ = rec.Generate(context.Background(), prompt)
	_, _ = rec.GenerateWithSchema(context.Background(), prompt, models.SchemaRequest{Schema: schema})

	// With different schema, the same prompt should produce two distinct fixture files.
	entries, _ := os.ReadDir(dir)
	if len(entries) != 2 {
		t.Errorf("expected 2 fixture files (plain + schema), got %d", len(entries))
	}
}
