package geval

import (
	"fmt"
	"strings"

	"github.com/jackdanger/deepeval-go/testcase"
)

// StepGenerationPrompt builds the prompt that asks the LLM to produce
// evaluation steps for the given criteria and parameters.
func StepGenerationPrompt(criteria string, params []testcase.Param) string {
	paramNames := make([]string, len(params))
	for i, p := range params {
		paramNames[i] = string(p)
	}
	return fmt.Sprintf(`Given the following evaluation criteria, generate a list of concise evaluation steps.
Each step should be actionable and refer to the test case fields listed.

Criteria: %s
Test case fields available: %s

Return a JSON object with a single key "steps" whose value is an array of strings.
Example: {"steps": ["Step 1: ...", "Step 2: ..."]}`,
		criteria,
		strings.Join(paramNames, ", "),
	)
}

// ScorePrompt builds the prompt that asks the LLM to score a test case.
func ScorePrompt(steps []string, tc *testcase.LLMTestCase) string {
	var sb strings.Builder
	sb.WriteString("Using the evaluation steps below, score the test case on a scale from 0 to 10.\n\n")
	sb.WriteString("Evaluation Steps:\n")
	for i, s := range steps {
		sb.WriteString(fmt.Sprintf("%d. %s\n", i+1, s))
	}
	sb.WriteString("\nTest Case:\n")
	if tc.Input != "" {
		sb.WriteString(fmt.Sprintf("Input: %s\n", tc.Input))
	}
	if tc.ActualOutput != "" {
		sb.WriteString(fmt.Sprintf("Actual Output: %s\n", tc.ActualOutput))
	}
	if tc.ExpectedOutput != "" {
		sb.WriteString(fmt.Sprintf("Expected Output: %s\n", tc.ExpectedOutput))
	}
	if len(tc.Context) > 0 {
		sb.WriteString(fmt.Sprintf("Context: %s\n", strings.Join(tc.Context, "; ")))
	}
	if len(tc.RetrievalContext) > 0 {
		sb.WriteString(fmt.Sprintf("Retrieval Context: %s\n", strings.Join(tc.RetrievalContext, "; ")))
	}
	sb.WriteString(`
Return a JSON object with keys "score" (integer 0-10) and "reason" (string).
Example: {"score": 8, "reason": "The output is mostly accurate but missing detail X."}`)
	return sb.String()
}
