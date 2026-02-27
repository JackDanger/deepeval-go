package conversational

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// KnowledgeRetention measures whether the chatbot correctly retains and uses
// information shared by the user in earlier turns.
// Score 0–10 (10 = perfect retention). Mirrors Python's KnowledgeRetentionMetric.
type KnowledgeRetention struct {
	metrics.BaseMetric
	Model models.LLM
}

func NewKnowledgeRetention(model models.LLM) *KnowledgeRetention {
	return &KnowledgeRetention{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (k *KnowledgeRetention) Name() string { return "KnowledgeRetention" }

type knowledgeResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (k *KnowledgeRetention) MeasureConversation(ctx context.Context, tc *testcase.ConversationalTestCase) (metrics.Result, error) {
	if len(tc.Turns) == 0 {
		return metrics.Result{}, fmt.Errorf("knowledge_retention: ConversationalTestCase must have at least one turn")
	}

	raw, err := k.Model.GenerateWithSchema(ctx, knowledgeRetentionPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("knowledge_retention: LLM call failed: %w", err)
	}

	var resp knowledgeResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("knowledge_retention: invalid JSON (%w): %s", err, raw)
	}

	return k.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}

var _ metrics.ConversationalMetric = (*KnowledgeRetention)(nil)
