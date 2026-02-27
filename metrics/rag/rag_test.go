package rag_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/metrics/rag"
	"github.com/jackdanger/deepeval-go/testcase"
	"github.com/jackdanger/deepeval-go/testutil"
)

// --- Shared fixtures ---

const (
	highScore = `{"score": 9, "reason": "highly relevant"}`
	lowScore  = `{"score": 2, "reason": "not relevant"}`

	fullyClaimed  = `{"claims": ["Paris is the capital.", "France is in Europe."]}`
	allSupported  = `{"verdicts": [{"claim": "Paris is the capital.", "verdict": "yes", "reason": "stated in context"}, {"claim": "France is in Europe.", "verdict": "yes", "reason": "stated in context"}]}`
	halfSupported = `{"verdicts": [{"claim": "Paris is the capital.", "verdict": "yes", "reason": "ok"}, {"claim": "France is in Europe.", "verdict": "no", "reason": "not in context"}]}`

	allPrecisionYes = `{"verdicts": [{"index": 1, "verdict": "yes", "reason": "relevant"}, {"index": 2, "verdict": "yes", "reason": "relevant"}]}`
	halfPrecision   = `{"verdicts": [{"index": 1, "verdict": "yes", "reason": "ok"}, {"index": 2, "verdict": "no", "reason": "off-topic"}]}`

	allRecallYes  = `{"verdicts": [{"sentence": "Paris.", "verdict": "yes", "reason": "ok"}, {"sentence": "France.", "verdict": "yes", "reason": "ok"}]}`
	halfRecall    = `{"verdicts": [{"sentence": "Paris.", "verdict": "yes", "reason": "ok"}, {"sentence": "France.", "verdict": "no", "reason": "missing"}]}`

	allRelYes  = `{"verdicts": [{"index": 1, "verdict": "yes", "reason": "ok"}, {"index": 2, "verdict": "yes", "reason": "ok"}]}`
	halfRel    = `{"verdicts": [{"index": 1, "verdict": "yes", "reason": "ok"}, {"index": 2, "verdict": "no", "reason": "off-topic"}]}`
)

func ragTC() *testcase.LLMTestCase {
	return &testcase.LLMTestCase{
		Input:            "What is the capital of France?",
		ActualOutput:     "Paris is the capital of France.",
		ExpectedOutput:   "Paris is the capital of France.",
		RetrievalContext: []string{"France is a country in Europe.", "Paris is the capital of France."},
	}
}

// =========================================================================
// AnswerRelevancy
// =========================================================================

func TestAnswerRelevancyPass(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(highScore)
	m := rag.NewAnswerRelevancy(llm)

	r, err := m.Measure(context.Background(), ragTC())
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

func TestAnswerRelevancyFail(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(lowScore)
	m := rag.NewAnswerRelevancy(llm)

	r, _ := m.Measure(context.Background(), ragTC())
	if r.Score != 0.2 {
		t.Errorf("score = %v, want 0.2", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestAnswerRelevancyMissingInput(t *testing.T) {
	m := rag.NewAnswerRelevancy(testutil.NewMockLLM("m"))
	tc := &testcase.LLMTestCase{ActualOutput: "a"} // no Input
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestAnswerRelevancyLLMError(t *testing.T) {
	m := rag.NewAnswerRelevancy(testutil.NewErrorLLM("timeout"))
	_, err := m.Measure(context.Background(), ragTC())
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestAnswerRelevancyImplementsMetric(t *testing.T) {
	var _ metrics.Metric = rag.NewAnswerRelevancy(testutil.NewMockLLM("m"))
}

// =========================================================================
// Faithfulness
// =========================================================================

func TestFaithfulnessAllSupported(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract all factual claims", fullyClaimed).
		On("For each claim below", allSupported)
	m := rag.NewFaithfulness(llm)

	r, err := m.Measure(context.Background(), ragTC())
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

func TestFaithfulnessHalfSupported(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract all factual claims", fullyClaimed).
		On("For each claim below", halfSupported)
	m := rag.NewFaithfulness(llm)

	r, _ := m.Measure(context.Background(), ragTC())
	if r.Score != 0.5 {
		t.Errorf("score = %v, want 0.5", r.Score)
	}
}

func TestFaithfulnessNoClaims(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract all factual claims", `{"claims": []}`)
	m := rag.NewFaithfulness(llm)

	r, _ := m.Measure(context.Background(), ragTC())
	if r.Score != 1.0 {
		t.Errorf("no claims should score 1.0, got %v", r.Score)
	}
}

func TestFaithfulnessBreakdown(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("Extract all factual claims", fullyClaimed).
		On("For each claim below", allSupported)
	m := rag.NewFaithfulness(llm)

	r, _ := m.Measure(context.Background(), ragTC())
	if len(r.ScoreBreakdown) == 0 {
		t.Error("expected per-claim score breakdown")
	}
}

func TestFaithfulnessMissingRetrievalContext(t *testing.T) {
	m := rag.NewFaithfulness(testutil.NewMockLLM("m"))
	tc := &testcase.LLMTestCase{ActualOutput: "a"}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFaithfulnessLLMError(t *testing.T) {
	m := rag.NewFaithfulness(testutil.NewErrorLLM("network error"))
	_, err := m.Measure(context.Background(), ragTC())
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFaithfulnessImplementsMetric(t *testing.T) {
	var _ metrics.Metric = rag.NewFaithfulness(testutil.NewMockLLM("m"))
}

// =========================================================================
// ContextualPrecision
// =========================================================================

func TestContextualPrecisionFull(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(allPrecisionYes)
	m := rag.NewContextualPrecision(llm)

	r, err := m.Measure(context.Background(), ragTC())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("score = %v, want 1.0", r.Score)
	}
}

func TestContextualPrecisionHalf(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(halfPrecision)
	m := rag.NewContextualPrecision(llm)

	r, _ := m.Measure(context.Background(), ragTC())
	if r.Score != 0.5 {
		t.Errorf("score = %v, want 0.5", r.Score)
	}
}

func TestContextualPrecisionMissingExpected(t *testing.T) {
	m := rag.NewContextualPrecision(testutil.NewMockLLM("m"))
	tc := &testcase.LLMTestCase{
		Input:            "q",
		RetrievalContext: []string{"ctx"},
		// no ExpectedOutput
	}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestContextualPrecisionImplementsMetric(t *testing.T) {
	var _ metrics.Metric = rag.NewContextualPrecision(testutil.NewMockLLM("m"))
}

// =========================================================================
// ContextualRecall
// =========================================================================

func TestContextualRecallFull(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(allRecallYes)
	m := rag.NewContextualRecall(llm)

	r, err := m.Measure(context.Background(), ragTC())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("score = %v, want 1.0", r.Score)
	}
}

func TestContextualRecallHalf(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(halfRecall)
	m := rag.NewContextualRecall(llm)

	r, _ := m.Measure(context.Background(), ragTC())
	if r.Score != 0.5 {
		t.Errorf("score = %v, want 0.5", r.Score)
	}
}

func TestContextualRecallMissingContext(t *testing.T) {
	m := rag.NewContextualRecall(testutil.NewMockLLM("m"))
	tc := &testcase.LLMTestCase{ExpectedOutput: "e"} // no RetrievalContext
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestContextualRecallImplementsMetric(t *testing.T) {
	var _ metrics.Metric = rag.NewContextualRecall(testutil.NewMockLLM("m"))
}

// =========================================================================
// ContextualRelevancy
// =========================================================================

func TestContextualRelevancyFull(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(allRelYes)
	m := rag.NewContextualRelevancy(llm)

	r, err := m.Measure(context.Background(), ragTC())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("score = %v, want 1.0", r.Score)
	}
}

func TestContextualRelevancyHalf(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(halfRel)
	m := rag.NewContextualRelevancy(llm)

	r, _ := m.Measure(context.Background(), ragTC())
	if r.Score != 0.5 {
		t.Errorf("score = %v, want 0.5", r.Score)
	}
}

func TestContextualRelevancyMissingInput(t *testing.T) {
	m := rag.NewContextualRelevancy(testutil.NewMockLLM("m"))
	tc := &testcase.LLMTestCase{RetrievalContext: []string{"ctx"}} // no Input
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestContextualRelevancyImplementsMetric(t *testing.T) {
	var _ metrics.Metric = rag.NewContextualRelevancy(testutil.NewMockLLM("m"))
}
