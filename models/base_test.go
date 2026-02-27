package models_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/models"
)

// staticLLM is a minimal in-package stub for the interface compile check.
type staticLLM struct{}

func (s *staticLLM) Name() string { return "static" }
func (s *staticLLM) Generate(_ context.Context, _ string) (string, error) {
	return "response", nil
}
func (s *staticLLM) GenerateWithSchema(_ context.Context, _ string, _ models.SchemaRequest) (string, error) {
	return `{"score": 1.0}`, nil
}
func (s *staticLLM) SupportsStructuredOutput() bool { return false }

func TestLLMInterfaceSatisfied(t *testing.T) {
	var _ models.LLM = &staticLLM{}
}

func TestGenerateReturnsResponse(t *testing.T) {
	llm := &staticLLM{}
	resp, err := llm.Generate(context.Background(), "hello")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp == "" {
		t.Fatal("expected non-empty response")
	}
}
