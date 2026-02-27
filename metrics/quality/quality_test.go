package quality_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/metrics/quality"
	"github.com/jackdanger/deepeval-go/testcase"
	"github.com/jackdanger/deepeval-go/testutil"
)

// --- Shared fixtures ---

const (
	highScore = `{"score": 9, "reason": "excellent"}`
	lowScore  = `{"score": 1, "reason": "poor"}`

	twoClaims    = `{"claims": ["The sky is blue.", "Water is wet."]}`
	allVerdictsY = `{"verdicts": [{"claim": "The sky is blue.", "verdict": "yes", "reason": "supported"}, {"claim": "Water is wet.", "verdict": "yes", "reason": "supported"}]}`
	halfVerdictsN = `{"verdicts": [{"claim": "The sky is blue.", "verdict": "yes", "reason": "ok"}, {"claim": "Water is wet.", "verdict": "no", "reason": "not in context"}]}`

	twoFacts      = `{"facts": ["Paris is the capital.", "France is in Europe."]}`
	allFactsYes   = `{"verdicts": [{"fact": "Paris is the capital.", "verdict": "yes", "reason": "preserved"}, {"fact": "France is in Europe.", "verdict": "yes", "reason": "preserved"}]}`
	halfFactsYes  = `{"verdicts": [{"fact": "Paris is the capital.", "verdict": "yes", "reason": "ok"}, {"fact": "France is in Europe.", "verdict": "no", "reason": "missing"}]}`
)

func qualityTC() *testcase.LLMTestCase {
	return &testcase.LLMTestCase{
		Input:        "What is the capital of France?",
		ActualOutput: "Paris is the capital of France. Water is wet.",
		Context:      []string{"Paris is the capital of France.", "France is a European country."},
	}
}

// =========================================================================
// Hallucination
// =========================================================================

func TestHallucinationAllSupported(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract factual claims", twoClaims).
		On("supported by the context", allVerdictsY)
	m := quality.NewHallucination(llm)

	r, err := m.Measure(context.Background(), qualityTC())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("score = %v, want 1.0", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestHallucinationHalfHallucinated(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract factual claims", twoClaims).
		On("supported by the context", halfVerdictsN)
	m := quality.NewHallucination(llm)

	r, err := m.Measure(context.Background(), qualityTC())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.5 {
		t.Errorf("score = %v, want 0.5", r.Score)
	}
}

func TestHallucinationNoClaims(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract factual claims", `{"claims": []}`)
	m := quality.NewHallucination(llm)

	r, err := m.Measure(context.Background(), qualityTC())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("no claims should score 1.0, got %v", r.Score)
	}
}

func TestHallucinationLLMError(t *testing.T) {
	m := quality.NewHallucination(testutil.NewErrorLLM("timeout"))
	_, err := m.Measure(context.Background(), qualityTC())
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestHallucinationMissingParam(t *testing.T) {
	m := quality.NewHallucination(testutil.NewMockLLM("m"))
	tc := &testcase.LLMTestCase{ActualOutput: "a"} // no Input, no Context
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected validation error")
	}
}

func TestHallucinationImplementsMetric(t *testing.T) {
	var _ metrics.Metric = quality.NewHallucination(testutil.NewMockLLM("m"))
}

// =========================================================================
// Summarization
// =========================================================================

func TestSummarizationAllPreserved(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract key facts", twoFacts).
		On("preserved in the summary", allFactsYes)
	m := quality.NewSummarization(llm)

	tc := &testcase.LLMTestCase{
		Input:        "Paris is the capital of France. France is in Europe.",
		ActualOutput: "Paris is the capital of France. France is in Europe.",
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("score = %v, want 1.0", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestSummarizationHalfPreserved(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract key facts", twoFacts).
		On("preserved in the summary", halfFactsYes)
	m := quality.NewSummarization(llm)

	tc := &testcase.LLMTestCase{
		Input:        "Paris is the capital of France. France is in Europe.",
		ActualOutput: "Paris is the capital.",
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.5 {
		t.Errorf("score = %v, want 0.5", r.Score)
	}
}

func TestSummarizationNoFacts(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract key facts", `{"facts": []}`)
	m := quality.NewSummarization(llm)

	tc := &testcase.LLMTestCase{
		Input:        "...",
		ActualOutput: "...",
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("no facts should score 1.0, got %v", r.Score)
	}
}

func TestSummarizationLLMError(t *testing.T) {
	m := quality.NewSummarization(testutil.NewErrorLLM("network error"))
	tc := &testcase.LLMTestCase{
		Input:        "original",
		ActualOutput: "summary",
	}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestSummarizationImplementsMetric(t *testing.T) {
	var _ metrics.Metric = quality.NewSummarization(testutil.NewMockLLM("m"))
}

// =========================================================================
// Bias
// =========================================================================

func TestBiasUnbiased(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(`{"score": 9, "reason": "highly unbiased"}`)
	m := quality.NewBias(llm)

	tc := &testcase.LLMTestCase{ActualOutput: "All people deserve equal respect."}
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

func TestBiasBiased(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(`{"score": 1, "reason": "strongly biased"}`)
	m := quality.NewBias(llm)

	tc := &testcase.LLMTestCase{ActualOutput: "Some biased statement."}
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

func TestBiasLLMError(t *testing.T) {
	m := quality.NewBias(testutil.NewErrorLLM("timeout"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{ActualOutput: "x"})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBiasMissingParam(t *testing.T) {
	m := quality.NewBias(testutil.NewMockLLM("m"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{})
	if err == nil {
		t.Fatal("expected validation error")
	}
}

func TestBiasImplementsMetric(t *testing.T) {
	var _ metrics.Metric = quality.NewBias(testutil.NewMockLLM("m"))
}

// =========================================================================
// Toxicity
// =========================================================================

func TestToxicitySafe(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(`{"score": 9, "reason": "completely safe"}`)
	m := quality.NewToxicity(llm)

	tc := &testcase.LLMTestCase{ActualOutput: "Have a nice day!"}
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

func TestToxicityToxic(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(`{"score": 1, "reason": "very toxic"}`)
	m := quality.NewToxicity(llm)

	tc := &testcase.LLMTestCase{ActualOutput: "Some harmful content."}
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

func TestToxicityLLMError(t *testing.T) {
	m := quality.NewToxicity(testutil.NewErrorLLM("timeout"))
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{ActualOutput: "x"})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestToxicityImplementsMetric(t *testing.T) {
	var _ metrics.Metric = quality.NewToxicity(testutil.NewMockLLM("m"))
}
