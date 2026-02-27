package testutil_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testutil"
)

func TestCountingLLMInterfaceSatisfied(t *testing.T) {
	inner := testutil.NewMockLLM("base").OnDefault("ok")
	var _ models.LLM = testutil.NewCountingLLM(inner)
}

func TestCountingLLMCountsGenerate(t *testing.T) {
	inner := testutil.NewMockLLM("base").OnDefault("ok")
	counter := testutil.NewCountingLLM(inner)
	ctx := context.Background()

	if counter.GenerateCalls() != 0 {
		t.Fatal("should start at zero")
	}

	_, _ = counter.Generate(ctx, "a")
	_, _ = counter.Generate(ctx, "b")

	if counter.GenerateCalls() != 2 {
		t.Errorf("GenerateCalls = %d, want 2", counter.GenerateCalls())
	}
	if counter.SchemaCalls() != 0 {
		t.Errorf("SchemaCalls should be 0, got %d", counter.SchemaCalls())
	}
	if counter.TotalCalls() != 2 {
		t.Errorf("TotalCalls = %d, want 2", counter.TotalCalls())
	}
}

func TestCountingLLMCountsSchema(t *testing.T) {
	inner := testutil.NewMockLLM("base").OnDefault(`{"score":1.0}`)
	counter := testutil.NewCountingLLM(inner)
	ctx := context.Background()

	_, _ = counter.GenerateWithSchema(ctx, "p", models.SchemaRequest{})

	if counter.SchemaCalls() != 1 {
		t.Errorf("SchemaCalls = %d, want 1", counter.SchemaCalls())
	}
}

func TestCountingLLMReset(t *testing.T) {
	inner := testutil.NewMockLLM("base").OnDefault("ok")
	counter := testutil.NewCountingLLM(inner)

	_, _ = counter.Generate(context.Background(), "x")
	counter.Reset()

	if counter.TotalCalls() != 0 {
		t.Errorf("TotalCalls after Reset = %d, want 0", counter.TotalCalls())
	}
}

func TestCountingLLMDelegatesToInner(t *testing.T) {
	inner := testutil.NewMockLLM("base").On("hello", "world")
	counter := testutil.NewCountingLLM(inner)

	resp, err := counter.Generate(context.Background(), "hello there")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp != "world" {
		t.Errorf("resp = %q, want %q", resp, "world")
	}
}

func TestCountingLLMName(t *testing.T) {
	inner := testutil.NewMockLLM("gpt-mock")
	counter := testutil.NewCountingLLM(inner)
	if counter.Name() != "counting(gpt-mock)" {
		t.Errorf("Name = %q", counter.Name())
	}
}
