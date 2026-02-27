package conversational

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// TurnRelevancy measures whether each assistant response is relevant to the
// preceding user message. Score = relevant_turns / total_assistant_turns.
type TurnRelevancy struct {
	metrics.BaseMetric
	Model models.LLM
}

func NewTurnRelevancy(model models.LLM) *TurnRelevancy {
	return &TurnRelevancy{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (t *TurnRelevancy) Name() string { return "TurnRelevancy" }

type turnVerdict struct {
	Turn    int    `json:"turn"`
	Verdict string `json:"verdict"` // "yes" or "no"
	Reason  string `json:"reason"`
}

type turnVerdictsResp struct {
	Verdicts []turnVerdict `json:"verdicts"`
}

func (t *TurnRelevancy) MeasureConversation(ctx context.Context, tc *testcase.ConversationalTestCase) (metrics.Result, error) {
	if len(tc.Turns) == 0 {
		return metrics.Result{}, fmt.Errorf("turn_relevancy: requires at least one turn")
	}

	raw, err := t.Model.GenerateWithSchema(ctx, turnRelevancyPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("turn_relevancy: LLM call failed: %w", err)
	}

	var resp turnVerdictsResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("turn_relevancy: invalid JSON (%w): %s", err, raw)
	}

	if len(resp.Verdicts) == 0 {
		return t.MakeResult(1.0, "No assistant turns to evaluate.", nil), nil
	}

	relevant := 0
	for _, v := range resp.Verdicts {
		if v.Verdict == "yes" {
			relevant++
		}
	}

	score := float64(relevant) / float64(len(resp.Verdicts))
	reason := fmt.Sprintf("%d of %d assistant turns are relevant to the preceding user message.", relevant, len(resp.Verdicts))
	return t.MakeResult(score, reason, nil), nil
}

var _ metrics.ConversationalMetric = (*TurnRelevancy)(nil)
