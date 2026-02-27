package testutil

import (
	"context"
	"sync/atomic"

	"github.com/jackdanger/deepeval-go/models"
)

// CountingLLM wraps another LLM and counts every call.
// Use it to verify that caching or batching reduces LLM calls.
//
// Usage:
//
//	inner := testutil.NewMockLLM("base").OnDefault(`{"score":1.0}`)
//	counter := testutil.NewCountingLLM(inner)
//	// ... run metric ...
//	if counter.GenerateCalls() > 1 { t.Error("expected only one LLM call") }
type CountingLLM struct {
	inner          models.LLM
	generateCalls  atomic.Int64
	schemaCalls    atomic.Int64
}

// NewCountingLLM wraps inner and counts calls.
func NewCountingLLM(inner models.LLM) *CountingLLM {
	return &CountingLLM{inner: inner}
}

// GenerateCalls returns the number of calls to Generate.
func (c *CountingLLM) GenerateCalls() int { return int(c.generateCalls.Load()) }

// SchemaCalls returns the number of calls to GenerateWithSchema.
func (c *CountingLLM) SchemaCalls() int { return int(c.schemaCalls.Load()) }

// TotalCalls returns the total number of LLM calls made.
func (c *CountingLLM) TotalCalls() int { return c.GenerateCalls() + c.SchemaCalls() }

// Reset zeroes all counters. The inner LLM is not reset.
func (c *CountingLLM) Reset() {
	c.generateCalls.Store(0)
	c.schemaCalls.Store(0)
}

func (c *CountingLLM) Name() string { return "counting(" + c.inner.Name() + ")" }

func (c *CountingLLM) Generate(ctx context.Context, prompt string) (string, error) {
	c.generateCalls.Add(1)
	return c.inner.Generate(ctx, prompt)
}

func (c *CountingLLM) GenerateWithSchema(ctx context.Context, prompt string, req models.SchemaRequest) (string, error) {
	c.schemaCalls.Add(1)
	return c.inner.GenerateWithSchema(ctx, prompt, req)
}

func (c *CountingLLM) SupportsStructuredOutput() bool {
	return c.inner.SupportsStructuredOutput()
}

var _ models.LLM = (*CountingLLM)(nil)
