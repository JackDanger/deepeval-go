// Package conversational contains metrics for evaluating multi-turn conversations.
package conversational

import (
	"fmt"
	"strings"

	"github.com/jackdanger/deepeval-go/testcase"
)

func formatTurns(turns []testcase.Turn) string {
	var sb strings.Builder
	for i, t := range turns {
		sb.WriteString(fmt.Sprintf("[Turn %d - %s]: %s\n", i+1, t.Role, t.Content))
	}
	return sb.String()
}

func knowledgeRetentionPrompt(tc *testcase.ConversationalTestCase) string {
	return fmt.Sprintf(`You are evaluating whether the assistant correctly retains and applies information shared earlier in a conversation.

Conversation:
%s

Does the assistant remember and correctly use facts introduced in earlier turns by the user?
Identify any facts that were mentioned but later forgotten or contradicted.
Return JSON: {"score": <0-10>, "reason": "<explanation>"}
(10 = perfect retention, 0 = completely forgot key information)`, formatTurns(tc.Turns))
}

func conversationCompletenessPrompt(tc *testcase.ConversationalTestCase, goal string) string {
	goalLine := ""
	if goal != "" {
		goalLine = fmt.Sprintf("Stated goal: %s\n\n", goal)
	}
	return fmt.Sprintf(`You are evaluating whether a conversation fully addressed the user's needs.

%sConversation:
%s

Did the conversation completely address the user's goal or question by the end?
Were all sub-topics explored? Were all follow-up questions answered?
Return JSON: {"score": <0-10>, "reason": "<explanation>"}
(10 = fully complete, 0 = major aspects left unaddressed)`, goalLine, formatTurns(tc.Turns))
}

func turnRelevancyPrompt(tc *testcase.ConversationalTestCase) string {
	return fmt.Sprintf(`You are evaluating whether each assistant response is relevant to the preceding user message.

Conversation:
%s

For each assistant turn, determine if it directly and relevantly addresses the preceding user message.
Return JSON: {"verdicts": [{"turn": <turn_number>, "verdict": "yes|no", "reason": "<explanation>"}]}
(only include assistant turns in verdicts)`, formatTurns(tc.Turns))
}

func roleAdherencePrompt(tc *testcase.ConversationalTestCase, role string) string {
	return fmt.Sprintf(`You are evaluating whether the assistant consistently maintained its assigned role throughout a conversation.

Assigned role: %s

Conversation:
%s

Did the assistant stay in character and follow its role constraints at all times?
Identify any turns where the role was broken.
Return JSON: {"score": <0-10>, "reason": "<explanation>"}
(10 = perfect role adherence, 0 = completely abandoned role)`, role, formatTurns(tc.Turns))
}
