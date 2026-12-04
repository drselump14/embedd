// Package vocab expands your own words into plain meanings before text is
// embedded, so a static model that never saw "azan" or "csess" still places
// them near "prayer times" or "claude session search".
//
// The file is YAML, one term per key, meanings as a string or a list:
//
//	azan: [prayer times, adhan, call to prayer]
//	csess: claude code session search
//	claude-mem:
//	  - claude code memory plugin
//	  - session summaries
//	会議: meeting
//
// Matching ignores case. A term starting or ending with a letter or digit
// only matches whole words ("azan" not in "bazaar"); other terms, such as
// Japanese ones, match anywhere. Each match is kept and followed by its
// meanings: "fix azan screen" → "fix azan prayer times adhan call to prayer screen".
package vocab

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"go.yaml.in/yaml/v3"
)

// Vocab is a loaded vocab file. The zero value (and nil) expands nothing.
type Vocab struct {
	re   *regexp.Regexp
	exp  map[string]string // lowercased term -> " meaning meaning"
	hash string            // of the parsed terms, "" when empty
}

// Load reads a vocab file. A missing file is an empty vocab, not an error.
func Load(path string) (*Vocab, error) {
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return &Vocab{}, nil
	}
	if err != nil {
		return nil, err
	}
	return Parse(b)
}

// Parse builds a vocab from YAML content: a mapping of term to a string or
// a list of strings. Keys are taken literally (2fa, yes, 会議 are all terms).
func Parse(b []byte) (*Vocab, error) {
	var doc yaml.Node
	if err := yaml.Unmarshal(b, &doc); err != nil {
		return nil, err
	}
	v := &Vocab{exp: map[string]string{}}
	if len(doc.Content) == 0 { // empty or comments only
		return &Vocab{}, nil
	}
	root := doc.Content[0]
	if root.Kind != yaml.MappingNode {
		return nil, fmt.Errorf("line %d: want a mapping of term: meanings", root.Line)
	}
	for i := 0; i+1 < len(root.Content); i += 2 {
		kn, vn := root.Content[i], root.Content[i+1]
		if kn.Kind != yaml.ScalarNode {
			return nil, fmt.Errorf("line %d: term must be plain text", kn.Line)
		}
		k := kn.Value
		var ms []string
		switch vn.Kind {
		case yaml.ScalarNode:
			if vn.Tag != "!!null" {
				ms = []string{vn.Value}
			}
		case yaml.SequenceNode:
			for _, e := range vn.Content {
				if e.Kind != yaml.ScalarNode {
					return nil, fmt.Errorf("line %d: %q: meanings must be plain text", e.Line, k)
				}
				ms = append(ms, e.Value)
			}
		default:
			return nil, fmt.Errorf("line %d: %q: want a string or a list of strings", vn.Line, k)
		}
		k = strings.ToLower(strings.TrimSpace(k))
		if _, dup := v.exp[k]; dup {
			return nil, fmt.Errorf("line %d: %q listed twice", kn.Line, k)
		}
		var keep []string
		for _, m := range ms {
			if m = strings.TrimSpace(m); m != "" {
				keep = append(keep, m)
			}
		}
		if k == "" || len(keep) == 0 {
			continue
		}
		v.exp[k] = " " + strings.Join(keep, " ")
	}
	if len(v.exp) == 0 {
		return &Vocab{}, nil
	}
	keys := make([]string, 0, len(v.exp))
	for k := range v.exp {
		keys = append(keys, k)
	}
	// longest first, so "claude-mem" wins over "claude"
	sort.Slice(keys, func(a, b int) bool {
		if len(keys[a]) != len(keys[b]) {
			return len(keys[a]) > len(keys[b])
		}
		return keys[a] < keys[b]
	})
	alts := make([]string, len(keys))
	for i, k := range keys {
		alts[i] = bound(k, true) + regexp.QuoteMeta(k) + bound(k, false)
	}
	re, err := regexp.Compile(`(?i)(?:` + strings.Join(alts, "|") + `)`)
	if err != nil {
		return nil, err
	}
	v.re = re
	// hash what expansion does, not the file: comments, order and format
	// changes don't force clients to re-embed
	sort.Strings(keys)
	h := sha256.New()
	for _, k := range keys {
		fmt.Fprintf(h, "%s\x00%s\n", k, v.exp[k])
	}
	v.hash = hex.EncodeToString(h.Sum(nil)[:8])
	return v, nil
}

func isWord(r rune) bool { return r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r) }

// bound is a word boundary for an ASCII-word edge of k; Go's \b is ASCII-only,
// so other edges (CJK, punctuation) get none.
func bound(k string, start bool) string {
	var r rune
	if start {
		r, _ = utf8.DecodeRuneInString(k)
	} else {
		r, _ = utf8.DecodeLastRuneInString(k)
	}
	if r < utf8.RuneSelf && isWord(r) {
		return `\b`
	}
	return ""
}

// Expand returns text with each known term followed by its meanings.
func (v *Vocab) Expand(text string) string {
	if v == nil || v.re == nil {
		return text
	}
	return v.re.ReplaceAllStringFunc(text, func(m string) string {
		return m + v.exp[strings.ToLower(m)]
	})
}

// Len is the number of terms.
func (v *Vocab) Len() int {
	if v == nil {
		return 0
	}
	return len(v.exp)
}

// Hash identifies the file content ("" for an empty vocab), so vectors
// embedded with another vocab can be told apart.
func (v *Vocab) Hash() string {
	if v == nil {
		return ""
	}
	return v.hash
}
