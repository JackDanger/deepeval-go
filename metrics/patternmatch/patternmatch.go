// Package patternmatch provides PatternMatch — a no-LLM metric that checks
// whether ActualOutput matches a regular expression.
// Mirrors Python deepeval.metrics.PatternMatchMetric.
package patternmatch

import (
	"context"
	"fmt"
	"regexp"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/testcase"
)

// PatternMatch scores 1.0 when ActualOutput matches the Pattern regexp, else 0.0.
type PatternMatch struct {
	metrics.BaseMetric
	// Pattern is the regular expression to match against ActualOutput.
	Pattern string

	compiled *regexp.Regexp
}

// New returns a PatternMatch for the given regular expression string.
// Returns an error if the pattern is invalid.
func New(pattern string) (*PatternMatch, error) {
	re, err := regexp.Compile(pattern)
	if err != nil {
		return nil, fmt.Errorf("patternmatch: invalid pattern %q: %w", pattern, err)
	}
	return &PatternMatch{
		BaseMetric: metrics.NewBaseMetric(),
		Pattern:    pattern,
		compiled:   re,
	}, nil
}

// MustNew is like New but panics on invalid pattern. Intended for use in tests
// and package-level variables where the pattern is a known literal.
func MustNew(pattern string) *PatternMatch {
	m, err := New(pattern)
	if err != nil {
		panic(err)
	}
	return m
}

func (p *PatternMatch) Name() string { return "PatternMatch" }

func (p *PatternMatch) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput}
}

func (p *PatternMatch) Measure(_ context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, p.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	var score float64
	var reason string
	if p.compiled.MatchString(tc.ActualOutput) {
		score = 1.0
		reason = fmt.Sprintf("ActualOutput matches pattern %q.", p.Pattern)
	} else {
		score = 0.0
		reason = fmt.Sprintf("ActualOutput does not match pattern %q.", p.Pattern)
	}

	return p.MakeResult(score, reason, nil), nil
}
