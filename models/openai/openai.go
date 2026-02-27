// Package openai provides an LLM adapter backed by the OpenAI API.
// Set OPENAI_API_KEY in the environment before use.
package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"os"

	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"

	"github.com/jackdanger/deepeval-go/models"
)

// Model is the default OpenAI model used when none is specified.
const DefaultModel = "gpt-4o"

// LLM is a models.LLM backed by the OpenAI chat completions API.
type LLM struct {
	client    openai.Client
	modelName string
}

// New creates an OpenAI LLM adapter.
// modelName defaults to DefaultModel ("gpt-4o") if empty.
// The API key is read from the OPENAI_API_KEY environment variable.
func New(modelName string) *LLM {
	if modelName == "" {
		modelName = DefaultModel
	}
	apiKey := os.Getenv("OPENAI_API_KEY")
	client := openai.NewClient(option.WithAPIKey(apiKey))
	return &LLM{client: client, modelName: modelName}
}

// NewWithKey creates an OpenAI LLM adapter with an explicit API key.
func NewWithKey(modelName, apiKey string) *LLM {
	if modelName == "" {
		modelName = DefaultModel
	}
	client := openai.NewClient(option.WithAPIKey(apiKey))
	return &LLM{client: client, modelName: modelName}
}

// Name implements models.LLM.
func (l *LLM) Name() string { return l.modelName }

// Generate implements models.LLM.
func (l *LLM) Generate(ctx context.Context, prompt string) (string, error) {
	resp, err := l.client.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
		Model: l.modelName,
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.UserMessage(prompt),
		},
	})
	if err != nil {
		return "", fmt.Errorf("openai: generate failed: %w", err)
	}
	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("openai: no choices in response")
	}
	return resp.Choices[0].Message.Content, nil
}

// GenerateWithSchema implements models.LLM.
// If req.Schema is provided, the response_format is set to json_schema.
// Otherwise it falls back to json_object mode.
func (l *LLM) GenerateWithSchema(ctx context.Context, prompt string, req models.SchemaRequest) (string, error) {
	params := openai.ChatCompletionNewParams{
		Model: l.modelName,
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.UserMessage(prompt),
		},
	}

	if req.Schema != nil {
		schemaBytes, err := json.Marshal(req.Schema)
		if err != nil {
			return "", fmt.Errorf("openai: marshalling schema: %w", err)
		}
		params.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONSchema: &openai.ResponseFormatJSONSchemaParam{
				JSONSchema: openai.ResponseFormatJSONSchemaJSONSchemaParam{
					Name:   "response",
					Schema: schemaBytes,
					Strict: openai.Bool(true),
				},
			},
		}
	} else {
		params.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONObject: &openai.ResponseFormatJSONObjectParam{},
		}
	}

	resp, err := l.client.Chat.Completions.New(ctx, params)
	if err != nil {
		return "", fmt.Errorf("openai: generate_with_schema failed: %w", err)
	}
	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("openai: no choices in response")
	}
	return resp.Choices[0].Message.Content, nil
}

// SupportsStructuredOutput implements models.LLM.
// GPT-4o and later support JSON schema response_format natively.
func (l *LLM) SupportsStructuredOutput() bool { return true }

var _ models.LLM = (*LLM)(nil)
