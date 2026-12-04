package vocab

import (
	"os"
	"path/filepath"
	"testing"
)

const sample = `
# my words
azan: [prayer times, adhan]
csess: claude code session search
claude-mem:
  - claude code memory plugin
claude: anthropic assistant
会議: meeting
empty: []
nothing:
`

func TestExpand(t *testing.T) {
	v, err := Parse([]byte(sample))
	if err != nil {
		t.Fatal(err)
	}
	if v.Len() != 5 || v.Hash() == "" {
		t.Fatalf("len=%d hash=%q", v.Len(), v.Hash())
	}
	for in, want := range map[string]string{
		"fix Azan screen":         "fix Azan prayer times adhan screen",
		"bazaar azans":            "bazaar azans", // whole words only
		"csess, then claude-mem.": "csess claude code session search, then claude-mem claude code memory plugin.",
		"claude rocks":            "claude anthropic assistant rocks",
		"明日の会議資料":                 "明日の会議 meeting資料", // no word boundary for CJK
		"nothing here":            "nothing here",
	} {
		if got := v.Expand(in); got != want {
			t.Errorf("Expand(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestLoad(t *testing.T) {
	dir := t.TempDir()
	v, err := Load(filepath.Join(dir, "missing.yaml"))
	if err != nil || v.Len() != 0 || v.Hash() != "" || v.Expand("azan") != "azan" {
		t.Fatalf("missing file: %v %v", v, err)
	}
	var nilV *Vocab
	if nilV.Expand("x") != "x" || nilV.Len() != 0 {
		t.Fatal("nil vocab should expand nothing")
	}
	bad := filepath.Join(dir, "bad.yaml")
	for _, b := range []string{
		"azan: {a: b}\n",     // mapping as meaning
		"azan: [[x]]\n",      // nested list
		"azan: [x\n",         // broken yaml
		"- azan\n",           // not a mapping
		"azan: x\nAzan: y\n", // same term twice (case-insensitive)
	} {
		os.WriteFile(bad, []byte(b), 0o644)
		if _, err := Load(bad); err == nil {
			t.Errorf("%q should fail", b)
		}
	}
}

func TestHashIgnoresFormat(t *testing.T) {
	a, _ := Parse([]byte("azan: [prayer times, adhan]\ncsess: session search\n"))
	b, _ := Parse([]byte("# comment\ncsess:   session search\nazan:\n  - prayer times\n  - adhan\n"))
	c, _ := Parse([]byte("azan: [prayer times]\ncsess: session search\n"))
	if a.Hash() != b.Hash() {
		t.Error("same terms, different format: hash changed")
	}
	if a.Hash() == c.Hash() {
		t.Error("different meanings: same hash")
	}
	n, _ := Parse([]byte("2fa: two factor\nyes: agree\n"))
	if n.Expand("enable 2fa") != "enable 2fa two factor" || n.Expand("say yes") != "say yes agree" {
		t.Errorf("literal keys: %q / %q", n.Expand("enable 2fa"), n.Expand("say yes"))
	}
}
