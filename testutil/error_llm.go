package testutil

import (
	"context"
	"errors"

	"github.com/jackdanger/deepeval-go/models"
)

// ErrorLLM is a digital twin that always returns the configured error.
// Use it to test a metric's error-handling paths.
//
// Usage:
//
//	llm := testutil.NewErrorLLM("connection refused")
type ErrorLLM struct {
	name string
	err  error
}

// NewErrorLLM creates an ErrorLLM that always returns the given error message.
func NewErrorLLM(errMsg string) *ErrorLLM {
	return &ErrorLLM{name: "error-llm", err: errors.New(errMsg)}
}

func (e *ErrorLLM) Name() string { return e.name }

func (e *ErrorLLM) Generate(_ context.Context, _ string) (string, error) {
	return "", e.err
}

func (e *ErrorLLM) GenerateWithSchema(_ context.Context, _ string, _ models.SchemaRequest) (string, error) {
	return "", e.err
}

func (e *ErrorLLM) SupportsStructuredOutput() bool { return false }

var _ models.LLM = (*ErrorLLM)(nil)
