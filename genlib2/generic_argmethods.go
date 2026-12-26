package main

import (
	"fmt"
	"io"
	"reflect"
	"text/template"
)

// The result is the first index of the largest or the smallest value. NaN counts as both, like in PyTorch and in the Max and Min methods,
// and the comparison with it is false.
const argMethodLoopBody = `v := a[i]
if !set || {{if isFloat .Kind}}!(v {{if eq .ArgX "max"}}<={{else}}>={{end}} f){{else}}v {{if eq .ArgX "max"}}>{{else}}<{{end}} f{{end}} {
	set = true
	f = v
	{{.ArgX}} = i
	{{if isFloat .Kind -}}
	if v != v {
		return i
	}
	{{end -}}
}
`

const argMethodIter = `data := t.{{sliceOf .}}
tmp := make([]{{asType .}}, 0, lastSize)
for next, err = it.Next(); err == nil; next; err = it.Next() {
	tmp = append(tmp, data[next])
	if len(tmp) == lastSize {
		am := {{.ArgX | title}}(tmp)
		indices = append(indices, am)
		tmp = tmp[:0]
	}
}
return
`

type GenericArgMethod struct {
	ArgX   string
	Masked bool
	Range  string

	Kind reflect.Kind
}

func (fn *GenericArgMethod) Name() string {
	switch {
	case fn.ArgX == "max" && fn.Masked:
		return "ArgmaxMasked"
	case fn.ArgX == "min" && fn.Masked:
		return "ArgminMasked"
	case fn.ArgX == "max" && !fn.Masked:
		return "Argmax"
	case fn.ArgX == "min" && !fn.Masked:
		return "Argmin"
	}
	panic("Unreachable")
}

func (fn *GenericArgMethod) Signature() *Signature {
	paramNames := []string{"a"}
	paramTemplates := []*template.Template{sliceType}

	if fn.Masked {
		paramNames = append(paramNames, "mask")
		paramTemplates = append(paramTemplates, boolsType)
	}
	return &Signature{
		Name:           fn.Name(),
		NameTemplate:   typeAnnotatedName,
		ParamNames:     paramNames,
		ParamTemplates: paramTemplates,
		Kind:           fn.Kind,
	}
}

func (fn *GenericArgMethod) WriteBody(w io.Writer) {
	T := template.Must(template.New(fn.Name()).Funcs(funcs).Parse(genericLoopRaw))
	template.Must(T.New("loopbody").Parse(argMethodLoopBody))
	if fn.Masked {
		template.Must(T.New("check").Parse(maskCheck))
	} else {
		template.Must(T.New("check").Parse(""))
	}
	genericArgmaxVarDecl.Execute(w, fn)
	T.Execute(w, fn)
	fmt.Fprintf(w, "\nreturn %s\n", fn.ArgX)
}

func (fn *GenericArgMethod) Write(w io.Writer) {
	sig := fn.Signature()
	w.Write([]byte("func "))
	sig.Write(w)
	w.Write([]byte("int {\n"))
	fn.WriteBody(w)
	w.Write([]byte("}\n\n"))
}

func generateGenericArgMethods(f io.Writer, ak Kinds) {
	var argMethods []*GenericArgMethod
	for _, k := range ak.Kinds {
		if !isOrd(k) {
			continue
		}
		m := &GenericArgMethod{
			ArgX:  "max",
			Kind:  k,
			Range: "a",
		}
		argMethods = append(argMethods, m)
	}

	// argmax
	for _, m := range argMethods {
		m.Write(f)
		m.Masked = true
	}

	for _, m := range argMethods {
		m.Write(f)
		m.Masked = false
		m.ArgX = "min"
	}
	// argmin
	for _, m := range argMethods {
		m.Write(f)
		m.Masked = true
	}

	for _, m := range argMethods {
		m.Write(f)
	}
}
