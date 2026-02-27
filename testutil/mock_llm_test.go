package testutil_test

import (
	"context"
	"strings"
	"testing"

	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testutil"
)

func TestMockLLMInterfaceSatisfied(t *testing.T) {
	var _ models.LLM = testutil.NewMockLLM("test")
}

func TestMockLLMName(t *testing.T) {
	llm := testutil.NewMockLLM("gpt-mock")
	if llm.Name() != "gpt-mock" {
		t.Errorf("Name = %q, want %q", llm.Name(), "gpt-mock")
	}
}

func TestMockLLMOnRule(t *testing.T) {
	llm := testutil.NewMockLLM("m").On("France", `{"answer":"Paris"}`)

	resp, err := llm.Generate(context.Background(), "What is the capital of France?")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp != `{"answer":"Paris"}` {
		t.Errorf("resp = %q", resp)
	}
}

func TestMockLLMOnDefaultFallback(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("France", `{"answer":"Paris"}`).
		OnDefault(`{"answer":"unknown"}`)

	resp, err := llm.Generate(context.Background(), "What is the capital of Germany?")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp != `{"answer":"unknown"}` {
		t.Errorf("resp = %q", resp)
	}
}

func TestMockLLMNoMatchError(t *testing.T) {
	llm := testutil.NewMockLLM("m").On("France", `{"answer":"Paris"}`)

	_, err := llm.Generate(context.Background(), "Completely unrelated prompt")
	if err == nil {
		t.Fatal("expected error when no rule matches and no default set")
	}
	if !strings.Contains(err.Error(), "no rule matched") {
		t.Errorf("error message should mention 'no rule matched', got: %v", err)
	}
}

func TestMockLLMFirstMatchWins(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("capital", `{"answer":"first"}`).
		On("France", `{"answer":"second"}`)

	resp, _ := llm.Generate(context.Background(), "capital of France")
	if resp != `{"answer":"first"}` {
		t.Errorf("expected first matching rule to win, got %q", resp)
	}
}

func TestMockLLMCallCount(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault("ok")

	ctx := context.Background()
	_, _ = llm.Generate(ctx, "a")
	_, _ = llm.Generate(ctx, "b")
	_, _ = llm.GenerateWithSchema(ctx, "c", models.SchemaRequest{})

	if llm.CallCount() != 3 {
		t.Errorf("CallCount = %d, want 3", llm.CallCount())
	}
}

func TestMockLLMReset(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault("ok")
	_, _ = llm.Generate(context.Background(), "x")

	llm.Reset()
	if llm.CallCount() != 0 {
		t.Errorf("CallCount after Reset = %d, want 0", llm.CallCount())
	}
}

func TestMockLLMCalls(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault("resp")
	_, _ = llm.Generate(context.Background(), "hello world")

	calls := llm.Calls()
	if len(calls) != 1 {
		t.Fatalf("Calls len = %d, want 1", len(calls))
	}
	if calls[0].Prompt != "hello world" {
		t.Errorf("Prompt = %q", calls[0].Prompt)
	}
	if calls[0].Result != "resp" {
		t.Errorf("Result = %q", calls[0].Result)
	}
}

func TestMockLLMStructuredOutput(t *testing.T) {
	llm := testutil.NewMockLLM("m")
	if llm.SupportsStructuredOutput() {
		t.Error("should not support structured output by default")
	}

	llm.WithStructuredOutput()
	if !llm.SupportsStructuredOutput() {
		t.Error("should support structured output after WithStructuredOutput")
	}
}

func TestMockLLMConcurrentSafe(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault("ok")
	ctx := context.Background()

	done := make(chan struct{})
	for i := 0; i < 20; i++ {
		go func() {
			_, _ = llm.Generate(ctx, "concurrent")
			done <- struct{}{}
		}()
	}
	for i := 0; i < 20; i++ {
		<-done
	}
	if llm.CallCount() != 20 {
		t.Errorf("CallCount = %d, want 20", llm.CallCount())
	}
}
