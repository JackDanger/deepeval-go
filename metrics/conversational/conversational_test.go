package conversational_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/metrics/conversational"
	"github.com/jackdanger/deepeval-go/testcase"
	"github.com/jackdanger/deepeval-go/testutil"
)

const (
	highScore = `{"score": 8, "reason": "good"}`
	lowScore  = `{"score": 2, "reason": "bad"}`
	allYes    = `{"verdicts": [{"turn": 2, "verdict": "yes", "reason": "relevant"}, {"turn": 4, "verdict": "yes", "reason": "relevant"}]}`
	halfYes   = `{"verdicts": [{"turn": 2, "verdict": "yes", "reason": "relevant"}, {"turn": 4, "verdict": "no", "reason": "off-topic"}]}`
)

func convoTC(turns ...string) *testcase.ConversationalTestCase {
	tc := &testcase.ConversationalTestCase{}
	roles := []string{"user", "assistant"}
	for i, content := range turns {
		tc.Turns = append(tc.Turns, testcase.Turn{
			Role:    roles[i%2],
			Content: content,
		})
	}
	return tc
}

func twoTurnConvo() *testcase.ConversationalTestCase {
	return convoTC("My name is Alice.", "Hello Alice! How can I help?", "What's my name?", "Your name is Alice.")
}

// =========================================================================
// KnowledgeRetention
// =========================================================================

func TestKnowledgeRetentionPass(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(highScore)
	m := conversational.NewKnowledgeRetention(llm)

	r, err := m.MeasureConversation(context.Background(), twoTurnConvo())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.8 {
		t.Errorf("score = %v, want 0.8", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestKnowledgeRetentionFail(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(lowScore)
	m := conversational.NewKnowledgeRetention(llm)
	r, _ := m.MeasureConversation(context.Background(), twoTurnConvo())
	if r.Score != 0.2 {
		t.Errorf("score = %v, want 0.2", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestKnowledgeRetentionEmptyTurns(t *testing.T) {
	m := conversational.NewKnowledgeRetention(testutil.NewMockLLM("m"))
	_, err := m.MeasureConversation(context.Background(), &testcase.ConversationalTestCase{})
	if err == nil {
		t.Fatal("expected error for empty turns")
	}
}

func TestKnowledgeRetentionLLMError(t *testing.T) {
	m := conversational.NewKnowledgeRetention(testutil.NewErrorLLM("timeout"))
	_, err := m.MeasureConversation(context.Background(), twoTurnConvo())
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKnowledgeRetentionImplementsInterface(t *testing.T) {
	var _ metrics.ConversationalMetric = conversational.NewKnowledgeRetention(testutil.NewMockLLM("m"))
}

// =========================================================================
// ConversationCompleteness
// =========================================================================

func TestConversationCompletenessPass(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(highScore)
	m := conversational.NewConversationCompleteness(llm)

	r, err := m.MeasureConversation(context.Background(), twoTurnConvo())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.8 {
		t.Errorf("score = %v, want 0.8", r.Score)
	}
}

func TestConversationCompletenessFail(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(lowScore)
	m := conversational.NewConversationCompleteness(llm)
	r, _ := m.MeasureConversation(context.Background(), twoTurnConvo())
	if r.Success {
		t.Error("expected failure")
	}
}

func TestConversationCompletenessWithGoal(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(highScore)
	m := conversational.NewConversationCompleteness(llm)
	m.Goal = "Help the user reset their password"
	_, err := m.MeasureConversation(context.Background(), twoTurnConvo())
	if err != nil {
		t.Fatalf("error with goal: %v", err)
	}
}

func TestConversationCompletenessEmptyTurns(t *testing.T) {
	m := conversational.NewConversationCompleteness(testutil.NewMockLLM("m"))
	_, err := m.MeasureConversation(context.Background(), &testcase.ConversationalTestCase{})
	if err == nil {
		t.Fatal("expected error for empty turns")
	}
}

func TestConversationCompletenessImplementsInterface(t *testing.T) {
	var _ metrics.ConversationalMetric = conversational.NewConversationCompleteness(testutil.NewMockLLM("m"))
}

// =========================================================================
// TurnRelevancy
// =========================================================================

func TestTurnRelevancyAllRelevant(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(allYes)
	m := conversational.NewTurnRelevancy(llm)

	r, err := m.MeasureConversation(context.Background(), twoTurnConvo())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("score = %v, want 1.0", r.Score)
	}
}

func TestTurnRelevancyHalfRelevant(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(halfYes)
	m := conversational.NewTurnRelevancy(llm)
	r, _ := m.MeasureConversation(context.Background(), twoTurnConvo())
	if r.Score != 0.5 {
		t.Errorf("score = %v, want 0.5", r.Score)
	}
}

func TestTurnRelevancyEmptyVerdicts(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(`{"verdicts": []}`)
	m := conversational.NewTurnRelevancy(llm)
	r, _ := m.MeasureConversation(context.Background(), twoTurnConvo())
	if r.Score != 1.0 {
		t.Errorf("empty verdicts should score 1.0, got %v", r.Score)
	}
}

func TestTurnRelevancyEmptyTurns(t *testing.T) {
	m := conversational.NewTurnRelevancy(testutil.NewMockLLM("m"))
	_, err := m.MeasureConversation(context.Background(), &testcase.ConversationalTestCase{})
	if err == nil {
		t.Fatal("expected error for empty turns")
	}
}

func TestTurnRelevancyImplementsInterface(t *testing.T) {
	var _ metrics.ConversationalMetric = conversational.NewTurnRelevancy(testutil.NewMockLLM("m"))
}

// =========================================================================
// RoleAdherence
// =========================================================================

func TestRoleAdherencePass(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(highScore)
	m := conversational.NewRoleAdherence(llm, "You are a helpful customer service agent for Acme Corp.")

	r, err := m.MeasureConversation(context.Background(), twoTurnConvo())
	if err != nil {
		t.Fatalf("error: %v", err)
	}
	if r.Score != 0.8 {
		t.Errorf("score = %v, want 0.8", r.Score)
	}
}

func TestRoleAdherenceFail(t *testing.T) {
	llm := testutil.NewMockLLM("m").OnDefault(lowScore)
	m := conversational.NewRoleAdherence(llm, "You are a pirate.")
	r, _ := m.MeasureConversation(context.Background(), twoTurnConvo())
	if r.Success {
		t.Error("expected failure")
	}
}

func TestRoleAdherenceEmptyRole(t *testing.T) {
	m := conversational.NewRoleAdherence(testutil.NewMockLLM("m"), "")
	_, err := m.MeasureConversation(context.Background(), twoTurnConvo())
	if err == nil {
		t.Fatal("expected error for empty role")
	}
}

func TestRoleAdherenceEmptyTurns(t *testing.T) {
	m := conversational.NewRoleAdherence(testutil.NewMockLLM("m"), "some role")
	_, err := m.MeasureConversation(context.Background(), &testcase.ConversationalTestCase{})
	if err == nil {
		t.Fatal("expected error for empty turns")
	}
}

func TestRoleAdherenceLLMError(t *testing.T) {
	m := conversational.NewRoleAdherence(testutil.NewErrorLLM("err"), "some role")
	_, err := m.MeasureConversation(context.Background(), twoTurnConvo())
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestRoleAdherenceImplementsInterface(t *testing.T) {
	var _ metrics.ConversationalMetric = conversational.NewRoleAdherence(testutil.NewMockLLM("m"), "role")
}
