// Package testcase defines the test case types used throughout deepeval-go.
// These mirror the Python deepeval.test_case module.
package testcase

// Param names that metrics use to declare their required inputs.
type Param string

const (
	ParamInput           Param = "input"
	ParamActualOutput    Param = "actual_output"
	ParamExpectedOutput  Param = "expected_output"
	ParamContext         Param = "context"
	ParamRetrievalContext Param = "retrieval_context"
	ParamToolsCalled     Param = "tools_called"
	ParamExpectedTools   Param = "expected_tools"
)

// ToolCall represents a single tool/function call made by an LLM.
type ToolCall struct {
	Name        string         `json:"name"`
	InputParams map[string]any `json:"input_params,omitempty"`
	Output      string         `json:"output,omitempty"`
}

// MLLMImage holds image data for multimodal test cases.
type MLLMImage struct {
	URL     string `json:"url,omitempty"`
	Base64  string `json:"base64,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
}

// LLMTestCase is the core test unit — it holds one interaction with an LLM
// and the data needed to evaluate it. Mirrors Python's LLMTestCase.
type LLMTestCase struct {
	// Input is the query or prompt sent to the LLM.
	Input string

	// ActualOutput is the response produced by the LLM under test.
	ActualOutput string

	// ExpectedOutput is the ground-truth answer (used by some metrics).
	ExpectedOutput string

	// Context is additional background knowledge provided to the LLM.
	Context []string

	// RetrievalContext is the chunks retrieved by a RAG system.
	RetrievalContext []string

	// ToolsCalled are the tools the LLM actually invoked.
	ToolsCalled []ToolCall

	// ExpectedTools are the tools the LLM should have invoked.
	ExpectedTools []ToolCall

	// Images are any images included in the test (multimodal).
	Images []MLLMImage

	// AdditionalMetadata holds arbitrary key/value data for custom metrics.
	AdditionalMetadata map[string]any
}

// Turn represents one exchange in a multi-turn conversation.
type Turn struct {
	Role    string `json:"role"` // "user" or "assistant"
	Content string `json:"content"`

	// Fields mirroring LLMTestCase for per-turn evaluation.
	RetrievalContext []string  `json:"retrieval_context,omitempty"`
	ToolsCalled      []ToolCall `json:"tools_called,omitempty"`
}

// ConversationalTestCase holds a full conversation for multi-turn evaluation.
type ConversationalTestCase struct {
	Turns    []Turn
	Chatbot  string // optional name of the chatbot being evaluated
	AdditionalMetadata map[string]any
}

// Golden is a reference example used for benchmarking.
type Golden struct {
	Input          string
	ExpectedOutput string
	Context        []string
	RetrievalContext []string
	AdditionalMetadata map[string]any
}
