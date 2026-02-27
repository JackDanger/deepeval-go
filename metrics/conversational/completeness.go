package conversational

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// ConversationCompleteness measures whether the conversation fully addressed
// the user's goal. Set Goal to provide the expected objective explicitly.
type ConversationCompleteness struct {
	metrics.BaseMetric
	Model models.LLM
	// Goal is the conversation's intended objective. Optional but improves accuracy.
	Goal string
}

func NewConversationCompleteness(model models.LLM) *ConversationCompleteness {
	return &ConversationCompleteness{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (c *ConversationCompleteness) Name() string { return "ConversationCompleteness" }

type completenessResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (c *ConversationCompleteness) MeasureConversation(ctx context.Context, tc *testcase.ConversationalTestCase) (metrics.Result, error) {
	if len(tc.Turns) == 0 {
		return metrics.Result{}, fmt.Errorf("conversation_completeness: requires at least one turn")
	}

	raw, err := c.Model.GenerateWithSchema(ctx, conversationCompletenessPrompt(tc, c.Goal), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("conversation_completeness: LLM call failed: %w", err)
	}

	var resp completenessResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("conversation_completeness: invalid JSON (%w): %s", err, raw)
	}

	return c.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}

var _ metrics.ConversationalMetric = (*ConversationCompleteness)(nil)
