// Package rag contains prompts and helpers shared across RAG metrics.
package rag

import (
	"fmt"
	"strings"

	"github.com/jackdanger/deepeval-go/testcase"
)

func joinContext(chunks []string) string {
	numbered := make([]string, len(chunks))
	for i, c := range chunks {
		numbered[i] = fmt.Sprintf("[%d] %s", i+1, c)
	}
	return strings.Join(numbered, "\n")
}

// --- Answer Relevancy ---

func answerRelevancyPrompt(tc *testcase.LLMTestCase) string {
	return fmt.Sprintf(`You are evaluating whether an LLM's response is relevant to the user's input.

Input: %s
Response: %s

Does the response directly and fully address the input?
Return JSON: {"score": <0-10>, "reason": "<explanation>"}`,
		tc.Input, tc.ActualOutput)
}

// --- Faithfulness ---

func faithfulnessClaimsPrompt(actualOutput string) string {
	return fmt.Sprintf(`Extract all factual claims from the following text as a JSON array of strings.

Text: %s

Return JSON: {"claims": ["claim1", "claim2", ...]}`,
		actualOutput)
}

func faithfulnessVerdictPrompt(claims []string, retrievalContext []string) string {
	claimsStr := strings.Join(claims, "\n- ")
	ctxStr := joinContext(retrievalContext)
	return fmt.Sprintf(`For each claim below, determine whether it is supported by the provided context.

Claims:
- %s

Context:
%s

Return JSON: {"verdicts": [{"claim": "...", "verdict": "yes"|"no", "reason": "..."}]}`,
		claimsStr, ctxStr)
}

// --- Contextual Precision ---

func contextualPrecisionPrompt(tc *testcase.LLMTestCase) string {
	ctxStr := joinContext(tc.RetrievalContext)
	return fmt.Sprintf(`You are evaluating whether the retrieved context chunks are relevant to answering the input.

Input: %s
Expected Output: %s

Retrieved Context:
%s

For each context chunk, decide if it is relevant (yes/no) to produce the expected output.
Return JSON: {"verdicts": [{"index": 1, "verdict": "yes"|"no", "reason": "..."}]}`,
		tc.Input, tc.ExpectedOutput, ctxStr)
}

// --- Contextual Recall ---

func contextualRecallPrompt(tc *testcase.LLMTestCase) string {
	ctxStr := joinContext(tc.RetrievalContext)
	return fmt.Sprintf(`You are evaluating how much of the expected output is supported by the retrieved context.

Expected Output: %s

Retrieved Context:
%s

For each sentence in the expected output, determine whether it is attributable to the context.
Return JSON: {"verdicts": [{"sentence": "...", "verdict": "yes"|"no", "reason": "..."}]}`,
		tc.ExpectedOutput, ctxStr)
}

// --- Contextual Relevancy ---

func contextualRelevancyPrompt(tc *testcase.LLMTestCase) string {
	ctxStr := joinContext(tc.RetrievalContext)
	return fmt.Sprintf(`You are evaluating how relevant each retrieved context chunk is to the input query.

Input: %s

Retrieved Context:
%s

For each context chunk, rate its relevance to the input (yes = relevant, no = not relevant).
Return JSON: {"verdicts": [{"index": 1, "verdict": "yes"|"no", "reason": "..."}]}`,
		tc.Input, ctxStr)
}
