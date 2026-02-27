package conversational

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// RoleAdherence measures whether the chatbot consistently maintained its assigned
// role/persona throughout the entire conversation.
// Set Role to the system prompt or persona description.
type RoleAdherence struct {
	metrics.BaseMetric
	Model models.LLM
	// Role is the chatbot's assigned persona or system-prompt description.
	Role string
}

func NewRoleAdherence(model models.LLM, role string) *RoleAdherence {
	return &RoleAdherence{BaseMetric: metrics.NewBaseMetric(), Model: model, Role: role}
}

func (r *RoleAdherence) Name() string { return "RoleAdherence" }

type roleAdherenceResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (r *RoleAdherence) MeasureConversation(ctx context.Context, tc *testcase.ConversationalTestCase) (metrics.Result, error) {
	if len(tc.Turns) == 0 {
		return metrics.Result{}, fmt.Errorf("role_adherence: requires at least one turn")
	}
	if r.Role == "" {
		return metrics.Result{}, fmt.Errorf("role_adherence: Role must be set")
	}

	raw, err := r.Model.GenerateWithSchema(ctx, roleAdherencePrompt(tc, r.Role), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("role_adherence: LLM call failed: %w", err)
	}

	var resp roleAdherenceResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("role_adherence: invalid JSON (%w): %s", err, raw)
	}

	return r.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}

var _ metrics.ConversationalMetric = (*RoleAdherence)(nil)
