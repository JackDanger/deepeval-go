// Package models defines the LLM interface and supporting types used by metrics
// when they need to call a language model. Mirrors Python's DeepEvalBaseLLM.
package models

import "context"

// SchemaRequest carries an optional JSON schema the model should follow.
type SchemaRequest struct {
	// Schema is a JSON Schema object (as map) that the response must conform to.
	// If nil, no schema constraint is applied.
	Schema map[string]any
}

// LLM is the interface every model adapter must satisfy.
// Metrics accept an LLM, not a concrete type, so that digital twins can be
// injected in tests.
type LLM interface {
	// Name returns a human-readable model identifier (e.g. "gpt-4o").
	Name() string

	// Generate sends a prompt and returns the model's text response.
	Generate(ctx context.Context, prompt string) (string, error)

	// GenerateWithSchema is like Generate but instructs the model to return
	// JSON conforming to req.Schema. Implementations that don't support
	// structured output may ignore the schema and return plain JSON.
	GenerateWithSchema(ctx context.Context, prompt string, req SchemaRequest) (string, error)

	// SupportsStructuredOutput reports whether the model natively enforces
	// JSON schema on its output (e.g. OpenAI's response_format feature).
	SupportsStructuredOutput() bool
}
