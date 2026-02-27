package testutil

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/jackdanger/deepeval-go/models"
)

// RecordingLLM is a digital twin that records real LLM responses to JSON
// fixture files and replays them on subsequent runs (offline / deterministic).
//
// Recording mode (RECORDING=true env var OR no fixture file exists):
//   - Calls the real inner LLM.
//   - Writes responses to fixtureDir/<hash>.json.
//
// Replay mode (default):
//   - Reads from fixtureDir/<hash>.json.
//   - Returns an error if the fixture is missing (prompts you to record first).
//
// The fixture key is SHA-256(prompt). Schema requests are keyed separately.
//
// Usage:
//
//	realLLM := openai.New("gpt-4o")
//	llm := testutil.NewRecordingLLM(realLLM, "testdata/fixtures/geval")
type RecordingLLM struct {
	mu         sync.Mutex
	inner      models.LLM
	fixtureDir string
	recording  bool // true = call real LLM and save; false = replay only
}

type fixture struct {
	Prompt   string `json:"prompt"`
	Response string `json:"response"`
}

// NewRecordingLLM creates a RecordingLLM.
// Set the RECORDING=true environment variable to record new fixtures.
func NewRecordingLLM(inner models.LLM, fixtureDir string) *RecordingLLM {
	return &RecordingLLM{
		inner:      inner,
		fixtureDir: fixtureDir,
		recording:  os.Getenv("RECORDING") == "true",
	}
}

func (r *RecordingLLM) Name() string { return "recording(" + r.inner.Name() + ")" }

func (r *RecordingLLM) Generate(ctx context.Context, prompt string) (string, error) {
	return r.fetch(ctx, prompt, nil)
}

func (r *RecordingLLM) GenerateWithSchema(ctx context.Context, prompt string, req models.SchemaRequest) (string, error) {
	return r.fetch(ctx, prompt, req.Schema)
}

func (r *RecordingLLM) SupportsStructuredOutput() bool {
	return r.inner.SupportsStructuredOutput()
}

func (r *RecordingLLM) fetch(ctx context.Context, prompt string, schema map[string]any) (string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	key := r.key(prompt, schema)
	path := filepath.Join(r.fixtureDir, key+".json")

	if !r.recording {
		return r.replay(path, prompt)
	}
	return r.record(ctx, path, prompt, schema)
}

func (r *RecordingLLM) replay(path, prompt string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return "", fmt.Errorf("RecordingLLM: fixture not found at %s — run with RECORDING=true to create it (prompt prefix: %.60s)", path, prompt)
		}
		return "", fmt.Errorf("RecordingLLM: reading fixture %s: %w", path, err)
	}
	var f fixture
	if err := json.Unmarshal(data, &f); err != nil {
		return "", fmt.Errorf("RecordingLLM: corrupt fixture %s: %w", path, err)
	}
	return f.Response, nil
}

func (r *RecordingLLM) record(ctx context.Context, path, prompt string, schema map[string]any) (string, error) {
	var (
		resp string
		err  error
	)
	if schema != nil {
		resp, err = r.inner.GenerateWithSchema(ctx, prompt, models.SchemaRequest{Schema: schema})
	} else {
		resp, err = r.inner.Generate(ctx, prompt)
	}
	if err != nil {
		return "", err
	}

	if err := os.MkdirAll(r.fixtureDir, 0o755); err != nil {
		return "", fmt.Errorf("RecordingLLM: creating fixture dir %s: %w", r.fixtureDir, err)
	}

	f := fixture{Prompt: prompt, Response: resp}
	data, _ := json.MarshalIndent(f, "", "  ")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return "", fmt.Errorf("RecordingLLM: writing fixture %s: %w", path, err)
	}
	return resp, nil
}

func (r *RecordingLLM) key(prompt string, schema map[string]any) string {
	h := sha256.New()
	h.Write([]byte(prompt))
	if schema != nil {
		b, _ := json.Marshal(schema)
		h.Write(b)
	}
	return strings.ToLower(fmt.Sprintf("%x", h.Sum(nil)))[:16]
}

var _ models.LLM = (*RecordingLLM)(nil)
