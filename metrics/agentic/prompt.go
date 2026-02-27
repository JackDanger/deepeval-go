package agentic

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/jackdanger/deepeval-go/testcase"
)

// taskCompletionPrompt builds the prompt for TaskCompletion.
func taskCompletionPrompt(tc *testcase.LLMTestCase) string {
	return fmt.Sprintf(`You are evaluating whether a task has been completed successfully.

Task (Input): %s

Agent Response (Actual Output): %s

Score the task completion on a scale from 0 to 10, where:
- 0 means the task was not attempted or completely failed
- 10 means the task has been completed fully and correctly

Return a JSON object with keys "score" (integer 0-10) and "reason" (string).
Example: {"score": 8, "reason": "The task was mostly completed but missed one step."}`,
		tc.Input,
		tc.ActualOutput,
	)
}

// argumentCorrectnessPrompt builds the prompt for ArgumentCorrectness.
func argumentCorrectnessPrompt(tc *testcase.LLMTestCase) string {
	var sb strings.Builder
	sb.WriteString("Evaluate whether the arguments match for each tool call.\n\n")
	sb.WriteString("For each pair of expected and actual tool calls listed below, determine if the arguments match.\n\n")

	// Pair up expected and actual by position, up to the shorter list length.
	count := len(tc.ExpectedTools)
	if len(tc.ToolsCalled) < count {
		count = len(tc.ToolsCalled)
	}

	for i := 0; i < count; i++ {
		exp := tc.ExpectedTools[i]
		act := tc.ToolsCalled[i]

		expParams, _ := json.Marshal(exp.InputParams)
		actParams, _ := json.Marshal(act.InputParams)

		sb.WriteString(fmt.Sprintf("Tool %d: %s\n", i+1, exp.Name))
		sb.WriteString(fmt.Sprintf("  Expected arguments: %s\n", string(expParams)))
		sb.WriteString(fmt.Sprintf("  Actual arguments:   %s\n\n", string(actParams)))
	}

	sb.WriteString(`For each tool, return a verdict of "yes" if the arguments match the expected values, or "no" if they do not.

Return a JSON object with a "verdicts" array. Each element must have:
- "tool": the tool name
- "verdict": "yes" or "no"
- "reason": brief explanation

Example: {"verdicts": [{"tool": "search", "verdict": "yes", "reason": "Arguments are identical."}, {"tool": "calc", "verdict": "no", "reason": "Wrong operator passed."}]}`)

	return sb.String()
}

// promptAlignmentPrompt builds the prompt for PromptAlignment.
func promptAlignmentPrompt(tc *testcase.LLMTestCase, instructions []string) string {
	var sb strings.Builder
	sb.WriteString("Evaluate whether the agent's response follows the instructions given to it.\n\n")

	if len(instructions) > 0 {
		sb.WriteString("Instructions the agent was given:\n")
		for i, inst := range instructions {
			sb.WriteString(fmt.Sprintf("%d. %s\n", i+1, inst))
		}
		sb.WriteString("\n")
	}

	sb.WriteString(fmt.Sprintf("Input: %s\n\n", tc.Input))
	sb.WriteString(fmt.Sprintf("Agent Response: %s\n\n", tc.ActualOutput))

	sb.WriteString(`Score how well the response follows the instructions on a scale from 0 to 10, where:
- 0 means the response completely ignores the instructions
- 10 means the response fully follows the instructions

Return a JSON object with keys "score" (integer 0-10) and "reason" (string).
Example: {"score": 7, "reason": "The response follows most instructions but ignored instruction 2."}`)

	return sb.String()
}
