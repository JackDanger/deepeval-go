// Package testutil provides digital twins for all external dependencies.
// Use these in tests instead of real LLM APIs.
package testutil

import (
	"context"
	"fmt"
	"strings"
	"sync"

	"github.com/jackdanger/deepeval-go/models"
)

// MockLLM is a digital twin for models.LLM.
// It returns scripted responses keyed by prompt substrings.
//
// Usage:
//
//	llm := testutil.NewMockLLM("test-model")
//	llm.On("capital of France", `{"score": 1.0, "reason": "correct"}`)
//	llm.OnDefault(`{"score": 0.5, "reason": "fallback"}`)
type MockLLM struct {
	mu           sync.Mutex
	name         string
	rules        []mockRule
	defaultResp  string
	calls        []MockCall
	structOutput bool
}

type mockRule struct {
	substring string
	response  string
}

// MockCall records a single call to Generate or GenerateWithSchema.
type MockCall struct {
	Prompt string
	Schema map[string]any // nil for plain Generate
	Result string
}

// NewMockLLM creates a new MockLLM with the given model name.
func NewMockLLM(name string) *MockLLM {
	return &MockLLM{name: name}
}

// On registers a response for prompts containing the given substring.
// Rules are checked in registration order; the first match wins.
func (m *MockLLM) On(promptSubstring, response string) *MockLLM {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.rules = append(m.rules, mockRule{substring: promptSubstring, response: response})
	return m
}

// OnDefault sets the fallback response used when no substring rule matches.
func (m *MockLLM) OnDefault(response string) *MockLLM {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.defaultResp = response
	return m
}

// WithStructuredOutput marks this mock as supporting structured output.
func (m *MockLLM) WithStructuredOutput() *MockLLM {
	m.structOutput = true
	return m
}

// Calls returns a copy of all recorded calls, in order.
func (m *MockLLM) Calls() []MockCall {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]MockCall, len(m.calls))
	copy(out, m.calls)
	return out
}

// CallCount returns the number of Generate/GenerateWithSchema calls made.
func (m *MockLLM) CallCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.calls)
}

// Reset clears recorded calls. Rules and default are preserved.
func (m *MockLLM) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = nil
}

// Name implements models.LLM.
func (m *MockLLM) Name() string { return m.name }

// Generate implements models.LLM.
func (m *MockLLM) Generate(_ context.Context, prompt string) (string, error) {
	resp, err := m.respond(prompt)
	m.record(MockCall{Prompt: prompt, Result: resp})
	return resp, err
}

// GenerateWithSchema implements models.LLM.
func (m *MockLLM) GenerateWithSchema(_ context.Context, prompt string, req models.SchemaRequest) (string, error) {
	resp, err := m.respond(prompt)
	m.record(MockCall{Prompt: prompt, Schema: req.Schema, Result: resp})
	return resp, err
}

// SupportsStructuredOutput implements models.LLM.
func (m *MockLLM) SupportsStructuredOutput() bool { return m.structOutput }

func (m *MockLLM) respond(prompt string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, r := range m.rules {
		if strings.Contains(prompt, r.substring) {
			return r.response, nil
		}
	}
	if m.defaultResp != "" {
		return m.defaultResp, nil
	}
	return "", fmt.Errorf("MockLLM %q: no rule matched prompt (len=%d): %.80s...", m.name, len(prompt), prompt)
}

func (m *MockLLM) record(c MockCall) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, c)
}

// Ensure MockLLM satisfies the interface at compile time.
var _ models.LLM = (*MockLLM)(nil)
