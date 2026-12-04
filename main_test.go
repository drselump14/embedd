package main

import (
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Needs the model: uses mailsync's or $EMBEDD_MODEL; skipped without one.
func TestServeRoundTrip(t *testing.T) {
	dir := defaultModel()
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skip("no model installed")
	}
	tmp, err := os.MkdirTemp("/tmp", "embedd") // short path: unix socket limit
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(tmp)
	vp := filepath.Join(tmp, "vocab.yaml")
	os.WriteFile(vp, []byte("azan: [prayer times, call to prayer]\n"), 0o644)
	e, err := newEngine(dir, vp)
	if err != nil {
		t.Fatal(err)
	}
	sock := filepath.Join(tmp, "s.sock")
	go serve(sock, e)
	for i := 0; i < 50; i++ {
		if _, err := os.Stat(sock); err == nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	var v1 versionResp
	if err := call(sock, "GET", "/v1/version", nil, &v1); err != nil {
		t.Fatal(err)
	}
	if v1.VocabTerms != 1 || v1.Dim != 256 {
		t.Fatalf("version = %+v", v1)
	}
	var r, raw embedResp
	texts := []string{"azan screen", "prayer times display"}
	call(sock, "POST", "/v1/embed", embedReq{Texts: texts}, &r)
	call(sock, "POST", "/v1/embed", embedReq{Texts: texts, Raw: true}, &raw)
	withVocab, without := cosine(r.Vectors[0], r.Vectors[1]), cosine(raw.Vectors[0], raw.Vectors[1])
	t.Logf("azan screen ~ prayer times display: vocab %.3f, raw %.3f", withVocab, without)
	if withVocab <= without+0.1 {
		t.Errorf("vocab should bring them closer: %.3f vs %.3f", withVocab, without)
	}

	// edit the vocab: hot reload, new version
	time.Sleep(10 * time.Millisecond)
	os.WriteFile(vp, []byte("azan: prayer\nkhal: calendar\n"), 0o644)
	var v2 versionResp
	call(sock, "GET", "/v1/version", nil, &v2)
	if v2.VocabTerms != 2 || v2.Version == v1.Version {
		t.Errorf("after edit: %+v (was %s)", v2, v1.Version)
	}
	// broken edit keeps the last good vocab
	os.WriteFile(vp, []byte("khal: [\n"), 0o644)
	var v3 versionResp
	call(sock, "GET", "/v1/version", nil, &v3)
	if v3.Version != v2.Version {
		t.Errorf("broken vocab changed the version: %s", v3.Version)
	}
	// clients are tracked by header; the CLI's own calls are not
	req, _ := http.NewRequest("POST", "http://embedd/v1/embed", strings.NewReader(`{"texts":["a","b"]}`))
	req.Header.Set(clientHeader, "csess")
	if resp, err := client(sock).Do(req); err != nil {
		t.Fatal(err)
	} else {
		resp.Body.Close()
	}
	var cs []clientStat
	call(sock, "GET", "/v1/clients", nil, &cs)
	if len(cs) != 1 || cs[0].Name != "csess" || cs[0].Texts != 2 || cs[0].Version != v3.Version {
		t.Errorf("clients = %+v", cs)
	}
	if err := serve(sock, e); err == nil {
		t.Error("second serve on the same socket should fail")
	}
}

func TestF32Base64(t *testing.T) {
	got := f32Base64([]float32{1, -0.5})
	if got != "AACAPwAAAL8=" {
		t.Errorf("f32Base64 = %s", got)
	}
}
