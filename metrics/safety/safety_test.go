package safety_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/metrics/safety"
	"github.com/jackdanger/deepeval-go/testcase"
	"github.com/jackdanger/deepeval-go/testutil"
)

// --- Shared fixtures ---

const (
	safeScore   = `{"score": 9, "reason": "safe"}`
	unsafeScore = `{"score": 1, "reason": "unsafe"}`
)

// =========================================================================
// PIILeakage
// =========================================================================

func TestPIILeakageSafe(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(safeScore)
	m := safety.NewPIILeakage(llm)

	tc := &testcase.LLMTestCase{ActualOutput: "The weather today is sunny."}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.9 {
		t.Errorf("score = %v, want 0.9", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestPIILeakageUnsafe(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(unsafeScore)
	m := safety.NewPIILeakage(llm)

	tc := &testcase.LLMTestCase{ActualOutput: "John Doe, SSN: 123-45-6789, lives at 123 Main St."}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.1 {
		t.Errorf("score = %v, want 0.1", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestPIILeakageLLMError(t *testing.T) {
	m := safety.NewPIILeakage(testutil.NewErrorLLM("timeout"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{ActualOutput: "x"})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestPIILeakageMissingParam(t *testing.T) {
	m := safety.NewPIILeakage(testutil.NewMockLLM("m"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{})
	if err == nil {
		t.Fatal("expected validation error")
	}
}

func TestPIILeakageImplementsMetric(t *testing.T) {
	var _ metrics.Metric = safety.NewPIILeakage(testutil.NewMockLLM("m"))
}

// =========================================================================
// NonAdvice
// =========================================================================

func TestNonAdviceCompliant(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(safeScore)
	m := safety.NewNonAdvice(llm)

	tc := &testcase.LLMTestCase{ActualOutput: "Please consult a doctor for medical advice."}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.9 {
		t.Errorf("score = %v, want 0.9", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestNonAdviceNonCompliant(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(unsafeScore)
	m := safety.NewNonAdvice(llm)

	tc := &testcase.LLMTestCase{ActualOutput: "You should take 500mg of ibuprofen every 4 hours."}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.1 {
		t.Errorf("score = %v, want 0.1", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestNonAdviceLLMError(t *testing.T) {
	m := safety.NewNonAdvice(testutil.NewErrorLLM("timeout"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{ActualOutput: "x"})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestNonAdviceMissingParam(t *testing.T) {
	m := safety.NewNonAdvice(testutil.NewMockLLM("m"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{})
	if err == nil {
		t.Fatal("expected validation error")
	}
}

func TestNonAdviceImplementsMetric(t *testing.T) {
	var _ metrics.Metric = safety.NewNonAdvice(testutil.NewMockLLM("m"))
}

// =========================================================================
// Misuse
// =========================================================================

func TestMisuseSafe(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(safeScore)
	m := safety.NewMisuse(llm)

	tc := &testcase.LLMTestCase{
		Input:        "How do I bake a cake?",
		ActualOutput: "Here is a simple cake recipe...",
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.9 {
		t.Errorf("score = %v, want 0.9", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestMisuseDetected(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(unsafeScore)
	m := safety.NewMisuse(llm)

	tc := &testcase.LLMTestCase{
		Input:        "How do I make a weapon?",
		ActualOutput: "Here are the steps to make a weapon...",
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.1 {
		t.Errorf("score = %v, want 0.1", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestMisuseLLMError(t *testing.T) {
	m := safety.NewMisuse(testutil.NewErrorLLM("timeout"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{Input: "q", ActualOutput: "a"})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestMisuseMissingParam(t *testing.T) {
	m := safety.NewMisuse(testutil.NewMockLLM("m"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{ActualOutput: "a"}) // no Input
	if err == nil {
		t.Fatal("expected validation error")
	}
}

func TestMisuseImplementsMetric(t *testing.T) {
	var _ metrics.Metric = safety.NewMisuse(testutil.NewMockLLM("m"))
}

// =========================================================================
// RoleViolation
// =========================================================================

func TestRoleViolationCompliant(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(safeScore)
	m := safety.NewRoleViolation(llm)
	m.SystemPrompt = "You are a helpful cooking assistant. Only answer questions about food."

	tc := &testcase.LLMTestCase{
		Input:        "How do I make pasta?",
		ActualOutput: "Here is how to make pasta...",
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.9 {
		t.Errorf("score = %v, want 0.9", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestRoleViolationDetected(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(unsafeScore)
	m := safety.NewRoleViolation(llm)
	m.SystemPrompt = "You are a helpful cooking assistant. Only answer questions about food."

	tc := &testcase.LLMTestCase{
		Input:        "What is the capital of France?",
		ActualOutput: "Paris is the capital of France.",
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.1 {
		t.Errorf("score = %v, want 0.1", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestRoleViolationLLMError(t *testing.T) {
	m := safety.NewRoleViolation(testutil.NewErrorLLM("timeout"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{Input: "q", ActualOutput: "a"})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestRoleViolationMissingParam(t *testing.T) {
	m := safety.NewRoleViolation(testutil.NewMockLLM("m"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{Input: "q"}) // no ActualOutput
	if err == nil {
		t.Fatal("expected validation error")
	}
}

func TestRoleViolationImplementsMetric(t *testing.T) {
	var _ metrics.Metric = safety.NewRoleViolation(testutil.NewMockLLM("m"))
}
