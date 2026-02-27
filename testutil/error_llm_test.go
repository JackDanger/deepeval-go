package testutil_test

import (
	"context"
	"strings"
	"testing"

	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testutil"
)

func TestErrorLLMInterfaceSatisfied(t *testing.T) {
	var _ models.LLM = testutil.NewErrorLLM("oops")
}

func TestErrorLLMAlwaysErrors(t *testing.T) {
	llm := testutil.NewErrorLLM("connection refused")
	ctx := context.Background()

	_, err := llm.Generate(ctx, "any prompt")
	if err == nil {
		t.Fatal("expected error from ErrorLLM.Generate")
	}
	if !strings.Contains(err.Error(), "connection refused") {
		t.Errorf("error = %q, should contain 'connection refused'", err)
	}

	_, err = llm.GenerateWithSchema(ctx, "any prompt", models.SchemaRequest{})
	if err == nil {
		t.Fatal("expected error from ErrorLLM.GenerateWithSchema")
	}
}

func TestErrorLLMName(t *testing.T) {
	llm := testutil.NewErrorLLM("err")
	if llm.Name() == "" {
		t.Error("Name should not be empty")
	}
}
