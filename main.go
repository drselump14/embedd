// embedd: a local text-embedding service shared by csess, mailsync and
// friends. One model, one vocab file of your own words, one version string
// so every client knows when to re-embed. Nothing leaves the machine.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/drselump14/embedd/internal/embed"
	"github.com/drselump14/embedd/internal/vocab"
)

var home, _ = os.UserHomeDir()

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func defaultSock() string {
	return envOr("EMBEDD_SOCK", filepath.Join(home, ".local", "state", "embedd", "embedd.sock"))
}

// defaultModel: $EMBEDD_MODEL, else the model mailsync already downloaded,
// else embedd's own (filled by `embedd fetch-model`).
func defaultModel() string {
	if d := os.Getenv("EMBEDD_MODEL"); d != "" {
		return d
	}
	ms := filepath.Join(home, ".local", "state", "mailsync", "models", "potion-multilingual-128M")
	if embed.Installed(ms) {
		return ms
	}
	return ownModel()
}

func ownModel() string {
	return filepath.Join(home, ".local", "share", "embedd", "models", "potion-multilingual-128M")
}

func defaultVocab() string {
	base := envOr("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	return envOr("EMBEDD_VOCAB", filepath.Join(base, "embedd", "vocab.yaml"))
}

// --- engine: model + vocab, hot-reloading the vocab file ---

type engine struct {
	model    *embed.Model
	modelID  string
	vocabPth string

	mu      sync.RWMutex
	vocab   *vocab.Vocab
	vocabSt string // size+mtime of the loaded file
	version string

	cmu     sync.Mutex
	clients map[string]*clientStat // by X-Embedd-Client name, since start
}

// clientStat is what embedd saw of one client since it started.
type clientStat struct {
	Name     string    `json:"name"`
	LastSeen time.Time `json:"last_seen"`
	Requests int64     `json:"requests"`
	Texts    int64     `json:"texts"`
	Version  string    `json:"version"` // served on the last request
}

// clientHeader names the calling tool (csess, mailsync); the embedd CLI
// itself isn't tracked.
const clientHeader = "X-Embedd-Client"

func (e *engine) seen(r *http.Request, texts int, ver string) {
	name := r.Header.Get(clientHeader)
	if name == "embedd-cli" {
		return
	}
	if name == "" {
		name = "unnamed"
	}
	e.cmu.Lock()
	defer e.cmu.Unlock()
	if e.clients == nil {
		e.clients = map[string]*clientStat{}
	}
	c := e.clients[name]
	if c == nil {
		c = &clientStat{Name: name}
		e.clients[name] = c
	}
	c.LastSeen, c.Version = time.Now(), ver
	c.Requests++
	c.Texts += int64(texts)
}

func (e *engine) clientList() []clientStat {
	e.cmu.Lock()
	defer e.cmu.Unlock()
	out := make([]clientStat, 0, len(e.clients))
	for _, c := range e.clients {
		out = append(out, *c)
	}
	sort.Slice(out, func(a, b int) bool { return out[a].LastSeen.After(out[b].LastSeen) })
	return out
}

// modelID identifies the model files (a retrained model gets a new one).
func modelStamp(dir string) string {
	h := sha256.New()
	for _, f := range []string{"tokenizer.json", "model.safetensors"} {
		if st, err := os.Stat(filepath.Join(dir, f)); err == nil {
			fmt.Fprintf(h, "%s %d %d\n", f, st.Size(), st.ModTime().UnixNano())
		}
	}
	return filepath.Base(dir) + "@" + hex.EncodeToString(h.Sum(nil)[:4])
}

func newEngine(modelDir, vocabPath string) (*engine, error) {
	if !embed.Installed(modelDir) {
		return nil, fmt.Errorf("no model in %s (run `embedd fetch-model`, or `mailsync index model`)", modelDir)
	}
	m, err := embed.Load(modelDir)
	if err != nil {
		return nil, err
	}
	e := &engine{model: m, modelID: modelStamp(modelDir), vocabPth: vocabPath}
	if err := e.reloadVocab(true); err != nil {
		m.Close()
		return nil, err
	}
	return e, nil
}

func fileStamp(path string) string {
	st, err := os.Stat(path)
	if err != nil {
		return "-"
	}
	return fmt.Sprintf("%d %d", st.Size(), st.ModTime().UnixNano())
}

// reloadVocab re-reads the vocab file if it changed. A broken file keeps the
// previous vocab (and is an error only at startup).
func (e *engine) reloadVocab(strict bool) error {
	st := fileStamp(e.vocabPth)
	e.mu.RLock()
	same := e.version != "" && st == e.vocabSt
	e.mu.RUnlock()
	if same {
		return nil
	}
	v, err := vocab.Load(e.vocabPth)
	if err != nil {
		err = fmt.Errorf("vocab %s: %w", e.vocabPth, err)
		if strict {
			return err
		}
		log.Printf("%v (keeping the previous vocab)", err)
		e.mu.Lock()
		e.vocabSt = st // don't retry until it changes again
		e.mu.Unlock()
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.vocab, e.vocabSt = v, st
	e.version = e.modelID + "+" + v.Hash()
	if v.Hash() == "" {
		e.version = e.modelID
	}
	log.Printf("vocab: %d terms, version %s", v.Len(), e.version)
	return nil
}

func (e *engine) snapshot() (*vocab.Vocab, string) {
	e.reloadVocab(false)
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.vocab, e.version
}

// --- HTTP over a unix socket ---

type embedReq struct {
	Texts []string `json:"texts"`
	Raw   bool     `json:"raw,omitempty"` // skip vocab expansion
	// Encoding "f32": vectors come back in VectorsF32 as base64 of
	// little-endian float32s, much cheaper than JSON numbers in bulk.
	Encoding string `json:"encoding,omitempty"`
}

type embedResp struct {
	Version    string      `json:"version"`
	Dim        int         `json:"dim"`
	Vectors    [][]float32 `json:"vectors,omitempty"`
	VectorsF32 []string    `json:"vectors_f32,omitempty"`
}

func f32Base64(v []float32) string {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return base64.StdEncoding.EncodeToString(b)
}

type versionResp struct {
	Version    string `json:"version"`
	Model      string `json:"model"`
	Dim        int    `json:"dim"`
	VocabTerms int    `json:"vocab_terms"`
	VocabFile  string `json:"vocab_file"`
}

const maxTexts = 4096

func (e *engine) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/version", func(w http.ResponseWriter, r *http.Request) {
		v, ver := e.snapshot()
		writeJSON(w, versionResp{ver, e.modelID, e.model.Dim, v.Len(), e.vocabPth})
	})
	mux.HandleFunc("POST /v1/embed", func(w http.ResponseWriter, r *http.Request) {
		var req embedReq
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<20)).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if len(req.Texts) > maxTexts {
			http.Error(w, fmt.Sprintf("at most %d texts per request", maxTexts), http.StatusRequestEntityTooLarge)
			return
		}
		if req.Encoding != "" && req.Encoding != "f32" {
			http.Error(w, `encoding: "f32" or empty`, http.StatusBadRequest)
			return
		}
		v, ver := e.snapshot()
		out := embedResp{Version: ver, Dim: e.model.Dim}
		if req.Raw {
			out.Version = e.modelID
		}
		for _, t := range req.Texts {
			if !req.Raw {
				t = v.Expand(t)
			}
			vec := e.model.Embed(t)
			if req.Encoding == "f32" {
				out.VectorsF32 = append(out.VectorsF32, f32Base64(vec))
			} else {
				out.Vectors = append(out.Vectors, vec)
			}
		}
		if out.Vectors == nil && out.VectorsF32 == nil {
			out.Vectors = [][]float32{}
		}
		if !req.Raw {
			e.seen(r, len(req.Texts), ver)
		}
		writeJSON(w, out)
	})
	mux.HandleFunc("GET /v1/clients", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, e.clientList())
	})
	mux.HandleFunc("POST /v1/expand", func(w http.ResponseWriter, r *http.Request) {
		var req struct{ Text string }
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		v, _ := e.snapshot()
		writeJSON(w, map[string]string{"text": v.Expand(req.Text)})
	})
	return mux
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func serve(sock string, e *engine) error {
	if err := os.MkdirAll(filepath.Dir(sock), 0o700); err != nil {
		return err
	}
	if c, err := net.DialTimeout("unix", sock, 200*time.Millisecond); err == nil {
		c.Close()
		return fmt.Errorf("already running on %s", sock)
	}
	os.Remove(sock) // stale
	ln, err := net.Listen("unix", sock)
	if err != nil {
		return err
	}
	os.Chmod(sock, 0o600) // only this user
	srv := &http.Server{Handler: e.handler(), ReadHeaderTimeout: 5 * time.Second}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		srv.Shutdown(sctx)
	}()
	log.Printf("listening on %s (model %s)", sock, e.modelID)
	if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	os.Remove(sock)
	return nil
}

// --- client side of the CLI ---

func client(sock string) *http.Client {
	return &http.Client{
		Timeout: 30 * time.Second,
		Transport: &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", sock)
		}},
	}
}

func call(sock, method, path string, body any, out any) error {
	var rd io.Reader
	if body != nil {
		b, _ := json.Marshal(body)
		rd = bytes.NewReader(b)
	}
	req, _ := http.NewRequest(method, "http://embedd"+path, rd)
	req.Header.Set(clientHeader, "embedd-cli")
	resp, err := client(sock).Do(req)
	if err != nil {
		return fmt.Errorf("embedd not running on %s? (%w)", sock, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("%s: %s", resp.Status, strings.TrimSpace(string(b)))
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

func cosine(a, b []float32) float32 {
	var s float32
	for i := range min(len(a), len(b)) {
		s += a[i] * b[i]
	}
	return s
}

const usage = `embedd: local text embeddings with your own vocab

  embedd serve                 run the service (launchd: see contrib/)
  embedd status                version, model, vocab of the running service
  embedd expand TEXT           show TEXT after vocab expansion
  embedd sim TEXT TEXT...      cosine of the first text to each other one
  embedd fetch-model           download the default model (~530 MB) if mailsync's isn't there

flags (before the command):
`

func main() {
	sock := flag.String("sock", defaultSock(), "unix socket (env EMBEDD_SOCK)")
	modelDir := flag.String("model", defaultModel(), "Model2Vec model dir (env EMBEDD_MODEL)")
	vocabPath := flag.String("vocab", defaultVocab(), "vocab file (env EMBEDD_VOCAB)")
	flag.Usage = func() {
		fmt.Fprint(os.Stderr, usage)
		flag.PrintDefaults()
	}
	flag.Parse()
	log.SetFlags(log.LstdFlags)
	log.SetPrefix("embedd: ")
	args := flag.Args()
	if len(args) == 0 {
		flag.Usage()
		os.Exit(2)
	}
	if err := run(args[0], args[1:], *sock, *modelDir, *vocabPath); err != nil {
		fmt.Fprintln(os.Stderr, "embedd:", err)
		os.Exit(1)
	}
}

func run(cmd string, args []string, sock, modelDir, vocabPath string) error {
	switch cmd {
	case "serve":
		e, err := newEngine(modelDir, vocabPath)
		if err != nil {
			return err
		}
		defer e.model.Close()
		return serve(sock, e)
	case "status":
		var v versionResp
		if err := call(sock, "GET", "/v1/version", nil, &v); err != nil {
			return err
		}
		fmt.Printf("version  %s\nmodel    %s (%d dims)\nvocab    %d terms in %s\nsocket   %s\n", v.Version, v.Model, v.Dim, v.VocabTerms, v.VocabFile, sock)
		var cs []clientStat
		if err := call(sock, "GET", "/v1/clients", nil, &cs); err != nil {
			return err
		}
		fmt.Println("\nclients since embedd started:")
		if len(cs) == 0 {
			fmt.Println("  none yet")
		}
		for _, c := range cs {
			state := "current"
			if c.Version != v.Version {
				state = "older version: re-embeds on its next pass"
			}
			fmt.Printf("  %-10s last %-8s %6d requests %9d texts  %s\n", c.Name, ago(c.LastSeen), c.Requests, c.Texts, state)
		}
		return nil
	case "expand":
		var out map[string]string
		if err := call(sock, "POST", "/v1/expand", map[string]string{"text": strings.Join(args, " ")}, &out); err != nil {
			return err
		}
		fmt.Println(out["text"])
		return nil
	case "sim":
		if len(args) < 2 {
			return errors.New("sim needs at least two texts")
		}
		var a, raw embedResp
		if err := call(sock, "POST", "/v1/embed", embedReq{Texts: args}, &a); err != nil {
			return err
		}
		if err := call(sock, "POST", "/v1/embed", embedReq{Texts: args, Raw: true}, &raw); err != nil {
			return err
		}
		fmt.Printf("%-40s %8s %8s\n", "vs "+clip(args[0], 36), "vocab", "raw")
		for i := 1; i < len(args); i++ {
			fmt.Printf("%-40s %8.3f %8.3f\n", clip(args[i], 40), cosine(a.Vectors[0], a.Vectors[i]), cosine(raw.Vectors[0], raw.Vectors[i]))
		}
		return nil
	case "fetch-model":
		dir := ownModel()
		if embed.Installed(modelDir) {
			fmt.Println("model already installed in", modelDir)
			return nil
		}
		return embed.Fetch(context.Background(), dir, func(file string, done, total int64) {
			fmt.Fprintf(os.Stderr, "\r%s %d/%d MB", file, done>>20, total>>20)
		})
	}
	return fmt.Errorf("unknown command %q (see embedd -h)", cmd)
}

func ago(t time.Time) string {
	d := time.Since(t).Round(time.Second)
	switch {
	case d < time.Minute:
		return d.String()
	case d < time.Hour:
		return d.Round(time.Minute).String()
	}
	return d.Round(time.Hour).String()
}

func clip(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}
