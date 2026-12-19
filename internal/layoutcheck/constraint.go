//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package layoutcheck

import (
	"fmt"
	"strings"
)

// parseConstraint derives the set of build contexts in which a //go:build expression is true, using the
// graph tool's context rules (scripts/inversion-graph/README.md § "Build contexts", and scc.awk's ctxmask,
// which the graph tool applies to the same expressions): an expression is a set, not a bucket.
//
// The browser context includes js and wasm. Integration is native only.
// Platform tags represent unspecified native platforms, so a platform
// tag and its negation can each hold in the native context. Negating a
// group containing any such tag also gives the native context. Other
// negations take the set complement across the two contexts.
//
// An expression whose set is empty admits no configured context. That is an error, never a mask: a zero
// mask would otherwise satisfy any golden row (see goldenSet.covers).
func parseConstraint(expr string) (contextMask, error) {
	expr = strings.TrimSpace(expr)
	expr = strings.TrimSpace(strings.TrimPrefix(expr, "//go:build "))
	if expr == "" || expr == tokenAll {
		return ctxAll, nil
	}
	p := &constraintParser{s: expr}
	v, err := p.parseOr()
	if err != nil {
		return 0, err
	}
	p.skipSpace()
	if p.pos != len(p.s) {
		return 0, fmt.Errorf("unexpected %q at %d in %q", p.s[p.pos:], p.pos, p.s)
	}
	if v.mask == 0 {
		return 0, fmt.Errorf("the constraint admits no configured context: %q", expr)
	}
	return v.mask, nil
}

// constraintValue is a parsed subexpression: its context set and whether it names an atom the abstraction
// cannot decide (a GOOS, an architecture or any tag other than js/wasm/integration).
type constraintValue struct {
	mask  contextMask
	plain bool
}

// atomMask is the set of contexts in which a positive build atom is true.
func atomMask(name string) contextMask {
	if name == "js" || name == tokenWasm {
		return ctxWasm
	}
	return ctxNative
}

// A negated platform or plain tag still represents a possible native build.
func negatedAtomMask(name string) contextMask {
	if name == atomIntegration {
		return ctxWasm
	}
	return ctxNative
}

// isPlainAtom reports whether a build atom is a GOOS, an architecture or another plain tag, which the
// two-context abstraction cannot decide.
func isPlainAtom(name string) bool {
	switch name {
	case "js", tokenWasm, atomIntegration:
		return false
	default:
		return true
	}
}

type constraintParser struct {
	s   string
	pos int
}

func (p *constraintParser) skipSpace() {
	for p.pos < len(p.s) && (p.s[p.pos] == ' ' || p.s[p.pos] == '\t') {
		p.pos++
	}
}

// parseOr parses `and ('||' and)*`.
func (p *constraintParser) parseOr() (constraintValue, error) {
	left, err := p.parseAnd()
	if err != nil {
		return constraintValue{}, err
	}
	for {
		p.skipSpace()
		if !strings.HasPrefix(p.s[p.pos:], "||") {
			return left, nil
		}
		p.pos += 2
		right, err := p.parseAnd()
		if err != nil {
			return constraintValue{}, err
		}
		left.mask |= right.mask
		left.plain = left.plain || right.plain
	}
}

// parseAnd parses `unary ('&&' unary)*`.
func (p *constraintParser) parseAnd() (constraintValue, error) {
	left, err := p.parseUnary()
	if err != nil {
		return constraintValue{}, err
	}
	for {
		p.skipSpace()
		if !strings.HasPrefix(p.s[p.pos:], "&&") {
			return left, nil
		}
		p.pos += 2
		right, err := p.parseUnary()
		if err != nil {
			return constraintValue{}, err
		}
		left.mask &= right.mask
		left.plain = left.plain || right.plain
	}
}

// parseUnary parses `'!' operand | '(' or ')' | atom`.
func (p *constraintParser) parseUnary() (constraintValue, error) {
	p.skipSpace()
	if p.pos >= len(p.s) {
		return constraintValue{}, fmt.Errorf("unexpected end of %q", p.s)
	}
	switch p.s[p.pos] {
	case '!':
		p.pos++
		return p.parseNegated()
	case '(':
		return p.parseGroup()
	default:
		return p.parseAtom()
	}
}

// parseNegated parses the operand of one `!` and returns the set of the whole negation.
func (p *constraintParser) parseNegated() (constraintValue, error) {
	p.skipSpace()
	if p.pos >= len(p.s) {
		return constraintValue{}, fmt.Errorf("unexpected end of %q", p.s)
	}
	switch p.s[p.pos] {
	case '!':
		// A double negation is its operand (a boolean identity).
		p.pos++
		return p.parseUnary()
	case '(':
		inner, err := p.parseGroup()
		if err != nil {
			return constraintValue{}, err
		}
		if inner.plain {
			// The negation of an undecidable atom cannot be decided either.
			return constraintValue{mask: ctxNative, plain: true}, nil
		}
		return constraintValue{mask: ctxAll &^ inner.mask}, nil
	default:
		return p.parseAtomName()
	}
}

// parseGroup parses `'(' or ')'`.
func (p *constraintParser) parseGroup() (constraintValue, error) {
	// p.pos points at '('.
	p.pos++
	v, err := p.parseOr()
	if err != nil {
		return constraintValue{}, err
	}
	p.skipSpace()
	if p.pos >= len(p.s) || p.s[p.pos] != ')' {
		return constraintValue{}, fmt.Errorf("missing ) in %q", p.s)
	}
	p.pos++
	return v, nil
}

// parseAtom parses one identifier and returns its positive set.
func (p *constraintParser) parseAtom() (constraintValue, error) {
	name, err := p.scanAtom()
	if err != nil {
		return constraintValue{}, err
	}
	return constraintValue{mask: atomMask(name), plain: isPlainAtom(name)}, nil
}

// parseAtomName parses one identifier and returns its negated set.
func (p *constraintParser) parseAtomName() (constraintValue, error) {
	name, err := p.scanAtom()
	if err != nil {
		return constraintValue{}, err
	}
	return constraintValue{mask: negatedAtomMask(name), plain: isPlainAtom(name)}, nil
}

// scanAtom reads one identifier.
func (p *constraintParser) scanAtom() (string, error) {
	start := p.pos
	for p.pos < len(p.s) {
		c := p.s[p.pos]
		if c == ' ' || c == '\t' || c == '(' || c == ')' || c == '!' || c == '&' || c == '|' {
			break
		}
		p.pos++
	}
	if start == p.pos {
		return "", fmt.Errorf("empty atom at %d in %q", start, p.s)
	}
	return p.s[start:p.pos], nil
}
