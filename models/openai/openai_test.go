package openai_test

import (
	"os"
	"testing"

	"github.com/jackdanger/deepeval-go/models"
	openaimodel "github.com/jackdanger/deepeval-go/models/openai"
)

func TestOpenAIImplementsLLM(t *testing.T) {
	var _ models.LLM = openaimodel.New("gpt-4o")
}

func TestOpenAIDefaultModel(t *testing.T) {
	llm := openaimodel.New("")
	if llm.Name() != openaimodel.DefaultModel {
		t.Errorf("Name = %q, want %q", llm.Name(), openaimodel.DefaultModel)
	}
}

func TestOpenAISupportsStructuredOutput(t *testing.T) {
	llm := openaimodel.New("gpt-4o")
	if !llm.SupportsStructuredOutput() {
		t.Error("gpt-4o should support structured output")
	}
}

func TestLiveGenerate(t *testing.T) {
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Skip("requires real LLM: OPENAI_API_KEY not set")
	}

	llm := openaimodel.NewWithKey("gpt-4o-mini", key)
	resp, err := llm.Generate(t.Context(), "Reply with exactly the word: PONG")
	if err != nil {
		t.Fatalf("Generate error: %v", err)
	}
	if resp == "" {
		t.Fatal("expected non-empty response")
	}
	t.Logf("Response: %s", resp)
}

func TestLiveGenerateWithSchema(t *testing.T) {
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Skip("requires real LLM: OPENAI_API_KEY not set")
	}

	llm := openaimodel.NewWithKey("gpt-4o-mini", key)
	resp, err := llm.GenerateWithSchema(t.Context(),
		`Rate this answer on a scale of 0-10. Input: "What is 2+2?" Answer: "4". Return JSON with keys score and reason.`,
		models.SchemaRequest{},
	)
	if err != nil {
		t.Fatalf("GenerateWithSchema error: %v", err)
	}
	if resp == "" {
		t.Fatal("expected non-empty response")
	}
	t.Logf("Response: %s", resp)
}
