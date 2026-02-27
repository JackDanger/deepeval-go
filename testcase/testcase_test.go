package testcase_test

import (
	"testing"

	"github.com/jackdanger/deepeval-go/testcase"
)

func TestLLMTestCaseFields(t *testing.T) {
	tc := testcase.LLMTestCase{
		Input:            "What is the capital of France?",
		ActualOutput:     "Paris",
		ExpectedOutput:   "Paris",
		Context:          []string{"France is a country in Europe."},
		RetrievalContext: []string{"Paris is the capital of France."},
	}

	if tc.Input == "" {
		t.Fatal("Input should not be empty")
	}
	if tc.ActualOutput != "Paris" {
		t.Errorf("ActualOutput = %q, want %q", tc.ActualOutput, "Paris")
	}
	if len(tc.RetrievalContext) != 1 {
		t.Errorf("RetrievalContext len = %d, want 1", len(tc.RetrievalContext))
	}
}

func TestToolCallFields(t *testing.T) {
	call := testcase.ToolCall{
		Name:        "search",
		InputParams: map[string]any{"query": "Paris"},
		Output:      "Paris is the capital of France.",
	}
	if call.Name != "search" {
		t.Errorf("Name = %q, want %q", call.Name, "search")
	}
}

func TestConversationalTestCase(t *testing.T) {
	ctc := testcase.ConversationalTestCase{
		Chatbot: "test-bot",
		Turns: []testcase.Turn{
			{Role: "user", Content: "Hello"},
			{Role: "assistant", Content: "Hi! How can I help?"},
		},
	}
	if len(ctc.Turns) != 2 {
		t.Errorf("Turns len = %d, want 2", len(ctc.Turns))
	}
}

func TestGolden(t *testing.T) {
	g := testcase.Golden{
		Input:          "What is 2+2?",
		ExpectedOutput: "4",
	}
	if g.Input != "What is 2+2?" {
		t.Errorf("Input = %q", g.Input)
	}
}
