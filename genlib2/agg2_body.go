package main

import "text/template"

// level 2 aggregation (tensor.StdEng) templates

const cmpPrepRaw = `var safe, incr, same bool
	if reuse, safe, _, incr, same, err = handleFuncOpts({{.VecVar}}.Shape(), {{.VecVar}}.Dtype(),  {{if .VV}}resultDataOrder(a, b){{else}}{{.VecVar}}.DataOrder(){{end}},false, opts...); err != nil{
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	if same, err = cmpResultType(reuse, {{.VecVar}}.Dtype(), incr, same); err != nil {
		return nil, errors.Wrap(err, "{{.Name}} failed")
	}
	if incr {
		retVal, err = e.{{if .VV}}{{if or (eq .Name "Eq") (eq .Name "Ne")}}El{{end}}{{.Name}}(a, b{{else}}{{.Name}}Scalar(t, s, leftTensor{{end}}, AsSameType())
		return e.addToIncr(reuse, retVal, err)
	}
	if reuse != nil {
		safe = true // the result is written to the reuse tensor
	}
	if !safe {
		same = true
	}
`

const arithPrepRaw = `var safe, toReuse, incr bool
	if reuse, safe, toReuse, incr, _, err = handleFuncOpts({{.VecVar}}.Shape(), {{.VecVar}}.Dtype(), {{if .VV}}resultDataOrder(a, b){{else}}{{.VecVar}}.DataOrder(){{end}}, true, opts...); err != nil{
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
`

const minmaxPrepRaw = `var safe, incr bool
	if reuse, safe, _, incr, _, err = handleFuncOpts({{.VecVar}}.Shape(), {{.VecVar}}.Dtype(), {{if .VV}}resultDataOrder(a, b){{else}}{{.VecVar}}.DataOrder(){{end}}, true, opts...); err != nil{
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	if incr {
		retVal, err = e.{{if .VV}}{{.Name}}(a, b{{else}}{{.Name}}Scalar(t, s, leftTensor{{end}})
		return e.addToIncr(reuse, retVal, err)
	}
`

const prepVVRaw = `if err = binaryCheck(a, b, {{.TypeClassCheck | lower}}Types); err != nil {
		return nil, errors.Wrapf(err, "{{.Name}} failed")
	}
	if isSparse(a) || isSparse(b) {
		return sparseBinary(a, b, {{or (eq .Name "Add") (eq .Name "Sub") (eq .Name "Mul")}}, e.{{if or (eq .Name "Eq") (eq .Name "Ne")}}El{{end}}{{.Name}}, opts...)
	}
	{{if not (eq .Name "Gt" "Gte" "Lt" "Lte" "Eq" "Ne") -}}
	if dest, incr := slowResult(opts, a, b); dest != nil {
		return writeTo(dest, incr, func(opts ...FuncOpt) (Tensor, error) { return e.{{.Name}}(a, b, opts...) })
	}
	{{end -}}
	a, b = preserveOperands(a, b, {{eq .TypeClassCheck "Number"}}, opts...)

	var reuse DenseTensor
	{{template "prep" . -}}
	if maskFn := maskResult(reuse, incr, a, b); maskFn != nil {
		defer func() { maskFn(retVal, err) }()
	}
	{{if or (eq .Name "Div") (eq .Name "Mod") -}}
	defer func() { err = unmaskedDivisionErr(err, b, a, b) }()
	{{end -}}

	typ := a.Dtype().Type
	var dataA, dataB, dataReuse *storage.Header
	var ait, bit, iit Iterator
	var useIter, swap bool
	if dataA, dataB, dataReuse, ait, bit, iit, useIter, swap, err = prepDataVV(a, b, reuse); err != nil {
		return nil, errors.Wrapf(err, "StdEng.{{.Name}}")
	}
`

const prepMixedRaw = `if err = unaryCheck(t, {{.TypeClassCheck | lower}}Types); err != nil {
		return nil, errors.Wrapf(err, "{{.Name}} failed")
	}

	if err = scalarDtypeCheck(t, s); err != nil {
		return nil, errors.Wrap(err, "{{.Name}} failed")
	}
	if m, ok := t.(*CS); ok {
		return sparseUnary(m, {{if eq .Name "Mul"}}true{{else if or (eq .Name "Div") (eq .Name "Mod")}}leftTensor{{else}}false{{end}}, func(t Tensor, opts ...FuncOpt) (Tensor, error) {
			return e.{{.Name}}Scalar(t, s, leftTensor, opts...)
		}, opts...)
	}
	{{if eq .Name "Pow" -}}
	if leftTensor && isTwo(s) {
		return e.Square(t, opts...)
	}
	{{end -}}
	{{if not (eq .Name "Gt" "Gte" "Lt" "Lte" "Eq" "Ne") -}}
	if dest, incr := slowResult(opts, t); dest != nil {
		return writeTo(dest, incr, func(opts ...FuncOpt) (Tensor, error) { return e.{{.Name}}Scalar(t, s, leftTensor, opts...) })
	}
	{{end -}}
	t = preserveOperand(t, opts...)

	var reuse DenseTensor
	{{template "prep" . -}}
	t = maskWithScalar(t, s, !safe && reuse == nil)
	if maskFn := maskResult(reuse, incr, t); maskFn != nil {
		defer func() { maskFn(retVal, err) }()
	}
	{{if or (eq .Name "Div") (eq .Name "Mod") -}}
	defer func() {
		if leftTensor {
			err = unmaskedDivisionErr(err, nil, t)
		} else {
			err = unmaskedDivisionErr(err, t, t)
		}
	}()
	{{end -}}
	a := t
	typ := t.Dtype().Type
	var ait, bit,  iit Iterator
	var dataA, dataB, dataReuse, scalarHeader *storage.Header
	var useIter, newAlloc bool

	if leftTensor {
		if dataA, dataB, dataReuse, ait, iit, useIter, newAlloc, err = prepDataVS(t, s, reuse); err != nil {
			return nil, errors.Wrapf(err, opFail, "StdEng.{{.Name}}")
		}
		scalarHeader = dataB
	} else {
		if dataA, dataB, dataReuse, bit, iit, useIter, newAlloc, err = prepDataSV(s, t, reuse); err != nil {
			return nil, errors.Wrapf(err, opFail, "StdEng.{{.Name}}")
		}
		scalarHeader = dataA
	}

`

const prepUnaryRaw = `if err = unaryCheck(a, {{.TypeClassCheck | lower}}Types); err != nil {
		err = errors.Wrapf(err, "{{.Name}} failed")
		return
	}
	if m, ok := a.(*CS); ok {
		return sparseUnary(m, {{keepsZeros .Name}}, e.{{.Name}}, opts...)
	}
	if dest, incr := slowResult(opts, a); dest != nil {
		return writeTo(dest, incr, func(opts ...FuncOpt) (Tensor, error) { return e.{{.Name}}(a, opts...) })
	}
	a = preserveOperand(a, opts...)

	var reuse DenseTensor
	var safe, toReuse, incr bool
	if reuse, safe, toReuse, incr, _, err = handleFuncOpts(a.Shape(), a.Dtype(), a.DataOrder(), true, opts...); err != nil {
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	if maskFn := maskResult(reuse, incr, a); maskFn != nil {
		defer func() { maskFn(retVal, err) }()
	}

	typ := a.Dtype().Type
	var ait, rit Iterator
	var dataA, dataReuse *storage.Header
	var useIter bool

	if dataA, dataReuse, ait, rit, useIter, err = prepDataUnary(a, reuse); err != nil{
		return nil, errors.Wrapf(err, opFail, "StdEng.{{.Name}}")
	}
	`

const agg2BodyRaw = `if useIter {
		switch {
		case incr:
			err = e.E.{{.Name}}IterIncr(typ, dataA, dataB, dataReuse, ait, bit, iit)
			retVal = reuse
		{{if .VV -}}
		case toReuse:
			storage.CopyIter(typ,dataReuse, dataA, iit, ait)
			ait.Reset()
			iit.Reset()
			err = e.E.{{.Name}}Iter(typ, dataReuse, dataB, iit, bit)
			retVal = reuse
		{{else -}}
		case toReuse && leftTensor:
			storage.CopyIter(typ, dataReuse, dataA, iit, ait)
			ait.Reset()
			iit.Reset()
			err = e.E.{{.Name}}Iter(typ, dataReuse, dataB, iit, bit)
			retVal = reuse
		case toReuse && !leftTensor:
			storage.CopyIter(typ, dataReuse, dataB, iit, bit)
			iit.Reset()
			bit.Reset()
			err = e.E.{{.Name}}Iter(typ, dataA, dataReuse, ait, iit)
			retVal = reuse
		{{end -}}
		case !safe:
			err = e.E.{{.Name}}Iter(typ, dataA, dataB, ait, bit)
			retVal = a
		default:
		{{if .VV -}}
			if swap {
				retVal = b.Clone().(Tensor)
			}else{
				retVal = a.Clone().(Tensor)
			}
			err = e.E.{{.Name}}Iter(typ, retVal.hdr(), dataB, ait, bit)
		{{else -}}
			retVal = a.Clone().(Tensor)
			if leftTensor {
				err = e.E.{{.Name}}Iter(typ, retVal.hdr(), dataB, ait, bit)
			} else {
				err = e.E.{{.Name}}Iter(typ, dataA, retVal.hdr(), ait, bit)
			}
		{{end -}}
		}
		{{if not .VV -}}
		if newAlloc{
		freeScalar(scalarHeader.Raw)
		}
		returnHeader(scalarHeader)
		{{end -}}
		return
	}
	switch {
	case incr:
		err = e.E.{{.Name}}Incr(typ, dataA, dataB, dataReuse)
		retVal = reuse
	{{if .VV -}}
	case toReuse:
		err = e.E.{{.Name}}Recv(typ, dataA, dataB, dataReuse)
		retVal = reuse
	{{else -}}
	case toReuse && leftTensor:
		storage.Copy(typ, dataReuse, dataA)
		err = e.E.{{.Name}}(typ, dataReuse, dataB)
		retVal = reuse
	case toReuse && !leftTensor:
		storage.Copy(typ, dataReuse, dataB)
		err = e.E.{{.Name}}(typ, dataA, dataReuse)
		{{if not .VV -}}
		if t.Shape().IsScalarEquiv() {
			storage.Copy(typ, dataReuse, dataA)
		}
		{{end -}}
		retVal = reuse
	{{end -}}
	case !safe:
		err = e.E.{{.Name}}(typ, dataA, dataB)
		{{if not .VV -}}
		if t.Shape().IsScalarEquiv() && !leftTensor {
			storage.Copy(typ, dataB, dataA)
		}
		{{end -}}
		retVal = a
	default:
		{{if .VV -}}
			if swap {
				retVal = b.Clone().(Tensor)
			}else{
				retVal = a.Clone().(Tensor)
			}
			err = e.E.{{.Name}}(typ, retVal.hdr(), dataB)
		{{else -}}
			retVal = a.Clone().(Tensor)
			switch {
			case leftTensor:
				err = e.E.{{.Name}}(typ, retVal.hdr(), dataB)
			case t.Shape().IsScalarEquiv():
				storage.Fill(typ, retVal.hdr(), dataA) // the result of two single elements is written to the first one
				err = e.E.{{.Name}}(typ, retVal.hdr(), dataB)
			default:
				err = e.E.{{.Name}}(typ, dataA, retVal.hdr())
			}
		{{end -}}
	}
	{{if not .VV -}}
	if newAlloc{
	freeScalar(scalarHeader.Raw)
	}
	returnHeader(scalarHeader)
	{{end -}}
	return
`

const agg2CmpBodyRaw = `// check to see if anything needs to be created
	switch {
	case same && safe && reuse == nil:
		{{if .VV -}}
		if swap{
			reuse = NewDense(b.Dtype(), b.Shape().Clone(), WithEngine(e))
		} else{
			reuse = NewDense(a.Dtype(), a.Shape().Clone(), WithEngine(e))
		}
		{{else -}}
		reuse = NewDense(a.Dtype(), a.Shape().Clone(), WithEngine(e))
		{{end -}}
		dataReuse = reuse.hdr()
		if useIter{
			iit = IteratorFromDense(reuse)
		} else {
			// the elements are written in the order of a
			matchDataOrder(reuse, a.DataOrder())
		}
	case !same && safe && reuse == nil:
		reuse = NewDense(Bool, a.Shape().Clone(), WithEngine(e))
		dataReuse =  reuse.hdr()
		if useIter{
			iit = IteratorFromDense(reuse)
		} else {
			// the elements are written in the order of a
			matchDataOrder(reuse, a.DataOrder())
		}
	}

	if useIter {
		switch {
		case !safe && same && reuse == nil:
			err = e.E.{{.Name}}SameIter(typ, dataA, dataB, ait, bit)
			retVal = a
		{{if .VV -}}
		case same && safe && reuse != nil:
			storage.CopyIter(typ,dataReuse,dataA, iit, ait)
			ait.Reset()
			iit.Reset()
			err = e.E.{{.Name}}SameIter(typ, dataReuse, dataB, iit, bit)
			retVal = reuse
		{{else -}}
		case same && safe && reuse != nil && !leftTensor:
			storage.CopyIter(typ,dataReuse,dataB, iit, bit)
			bit.Reset()
			iit.Reset()
			err = e.E.{{.Name}}SameIter(typ, dataA, dataReuse, ait, iit)
			retVal = reuse
		case same && safe && reuse != nil && leftTensor:
			storage.CopyIter(typ,dataReuse,dataA, iit, ait)
			ait.Reset()
			iit.Reset()
			err = e.E.{{.Name}}SameIter(typ, dataReuse, dataB, iit, bit)
			retVal = reuse
		{{end -}}
		default: // safe && bool
			err = e.E.{{.Name}}Iter(typ, dataA, dataB, dataReuse, ait, bit, iit)
			retVal = reuse
		}
		{{if not .VV -}}
		if newAlloc{
		freeScalar(scalarHeader.Raw)
		}
		returnHeader(scalarHeader)
		{{end -}}
		return
	}

	{{if not .VV -}}
	// handle special case where A and B have both len 1
	if len(dataA.Raw) == int(typ.Size()) && len(dataB.Raw) == int(typ.Size()) {
		switch {
		case same && safe && reuse != nil && leftTensor:
			storage.Copy(typ,dataReuse,dataA)
			err = e.E.{{.Name}}Same(typ, dataReuse, dataB)
			retVal = reuse
			return
		case same && safe && reuse != nil && !leftTensor:
			storage.Copy(typ,dataReuse,dataB)
			err = e.E.{{.Inv}}Same(typ, dataReuse, dataA)
			retVal = reuse
			return
		}
	}
	{{end -}}

	// standard
	switch {
		case !safe && same && reuse == nil:
			err = e.E.{{.Name}}Same(typ, dataA, dataB)
			retVal = a
		{{if .VV -}}
		case same && safe && reuse != nil:
			storage.Copy(typ,dataReuse,dataA)
			err = e.E.{{.Name}}Same(typ, dataReuse, dataB)
			retVal = reuse
		{{else -}}
		case same && safe && reuse != nil && leftTensor:
			storage.Copy(typ,dataReuse,dataA)
			err = e.E.{{.Name}}Same(typ, dataReuse, dataB)
			retVal = reuse
		case same && safe && reuse != nil && !leftTensor:
			storage.Copy(typ,dataReuse,dataB)
			err = e.E.{{.Name}}Same(typ, dataA, dataReuse)
			retVal = reuse
		{{end -}}
		default:
			err = e.E.{{.Name}}(typ, dataA, dataB, dataReuse)
			retVal = reuse
	}
	{{if not .VV -}}
	if newAlloc{
		freeScalar(scalarHeader.Raw)
	}
	returnHeader(scalarHeader)
	{{end -}}
	return
`

const agg2MinMaxBodyRaw = `// check to see if anything needs to be created
	if safe && reuse == nil {
		{{if .VV -}}
		if swap{
			reuse = NewDense(b.Dtype(), b.Shape().Clone(), WithEngine(e))
		} else{
			reuse = NewDense(a.Dtype(), a.Shape().Clone(), WithEngine(e))
		}
		{{else -}}
		reuse = NewDense(a.Dtype(), a.Shape().Clone(), WithEngine(e))
		{{end -}}
		dataReuse = reuse.hdr()
		if useIter{
			iit = IteratorFromDense(reuse)
		} else {
			// the elements are written in the order of a
			matchDataOrder(reuse, a.DataOrder())
		}
	}


	if useIter {
		switch {
		case !safe && reuse == nil:
			err = e.E.{{.Name}}Iter(typ, dataA, dataB, ait, bit)
			retVal = a
		{{if .VV -}}
		case reuse != nil:
			storage.CopyIter(typ,dataReuse,dataA, iit, ait)
			ait.Reset()
			iit.Reset()
			err = e.E.{{.Name}}Iter(typ, dataReuse, dataB, iit, bit)
			retVal = reuse
		{{else -}}
		case reuse != nil && !leftTensor:
			storage.CopyIter(typ,dataReuse,dataB, iit, bit)
			bit.Reset()
			iit.Reset()
			err = e.E.{{.Name}}Iter(typ, dataA, dataReuse, ait, iit)
			retVal = reuse
		case reuse != nil && leftTensor:
			storage.CopyIter(typ,dataReuse,dataA, iit, ait)
			ait.Reset()
			iit.Reset()
			err = e.E.{{.Name}}Iter(typ, dataReuse, dataB, iit, bit)
			retVal = reuse
		{{end -}}
		default: // safe && bool
			panic("Unreachable")
		}
		{{if not .VV -}}
		if newAlloc{
		freeScalar(scalarHeader.Raw)
		}
		returnHeader(scalarHeader)
		{{end -}}
		return
	}

	{{if not .VV -}}
	if !leftTensor && len(dataA.Raw) == int(typ.Size()) && len(dataB.Raw) == int(typ.Size()) {
		// when both have one element, the result is written to the first operand, which has to be the tensor
		dataA, dataB = dataB, dataA
		leftTensor = true
	}
	{{end -}}

	// standard
	switch {
		case !safe  && reuse == nil:
			err = e.E.{{.Name}}(typ, dataA, dataB)
			retVal = a
		{{if .VV -}}
		case reuse != nil:
			storage.Copy(typ,dataReuse,dataA)
			err = e.E.{{.Name}}(typ, dataReuse, dataB)
			retVal = reuse
		{{else -}}
		case reuse != nil && leftTensor:
			storage.Copy(typ,dataReuse,dataA)
			err = e.E.{{.Name}}(typ, dataReuse, dataB)
			retVal = reuse
		case reuse != nil && !leftTensor:
			storage.Copy(typ,dataReuse,dataB)
			err = e.E.{{.Name}}(typ, dataA, dataReuse)
			retVal = reuse
		{{end -}}
		default:
			panic("Unreachable")
	}
	{{if not .VV -}}
	if newAlloc{
		freeScalar(scalarHeader.Raw)
	}
	returnHeader(scalarHeader)
	{{end -}}
	return
`

const agg2UnaryBodyRaw = `
	if useIter{
		switch {
		case incr:
			cloned:= a.Clone().(Tensor)
			if err = e.E.{{.Name}}Iter(typ, cloned.hdr(), ait); err != nil {
				return nil, errors.Wrap(err, "Unable to perform {{.Name}}")
			}
			ait.Reset()
			err = e.E.AddIter(typ, dataReuse, cloned.hdr(), rit, ait)
			retVal = reuse
		case toReuse:
			storage.CopyIter(typ, dataReuse, dataA, rit, ait)
			rit.Reset()
			err = e.E.{{.Name}}Iter(typ, dataReuse, rit)
			retVal = reuse
		case !safe:
			err = e.E.{{.Name}}Iter(typ, dataA, ait)
			retVal = a
		default: // safe by default
			cloned := a.Clone().(Tensor)
			err = e.E.{{.Name}}Iter(typ, cloned.hdr(), ait)
			retVal = cloned
		}
		return
	}
		switch {
		case incr:
			cloned := a.Clone().(Tensor)
			if err = e.E.{{.Name}}(typ, cloned.hdr()); err != nil {
				return nil, errors.Wrap(err, "Unable to perform {{.Name}}")
			}
			err = e.E.Add(typ, dataReuse, cloned.hdr())
			retVal = reuse
		case toReuse:
			storage.Copy(typ, dataReuse, dataA)
			err = e.E.{{.Name}}(typ, dataReuse)
			retVal = reuse
		case !safe:
			err = e.E.{{.Name}}(typ, dataA)
			retVal = a
		default: // safe by default
			cloned := a.Clone().(Tensor)
			err = e.E.{{.Name}}(typ, cloned.hdr())
			retVal = cloned
		}
		return
`

var (
	prepVV         *template.Template
	prepMixed      *template.Template
	prepUnary      *template.Template
	agg2Body       *template.Template
	agg2CmpBody    *template.Template
	agg2UnaryBody  *template.Template
	agg2MinMaxBody *template.Template
)

func init() {
	prepVV = template.Must(template.New("prepVV").Funcs(funcs).Parse(prepVVRaw))
	prepMixed = template.Must(template.New("prepMixed").Funcs(funcs).Parse(prepMixedRaw))
	prepUnary = template.Must(template.New("prepUnary").Funcs(funcs).Parse(prepUnaryRaw))
	agg2Body = template.Must(template.New("agg2body").Funcs(funcs).Parse(agg2BodyRaw))
	agg2CmpBody = template.Must(template.New("agg2CmpBody").Funcs(funcs).Parse(agg2CmpBodyRaw))
	agg2UnaryBody = template.Must(template.New("agg2UnaryBody").Funcs(funcs).Parse(agg2UnaryBodyRaw))
	agg2MinMaxBody = template.Must(template.New("agg2MinMaxBody").Funcs(funcs).Parse(agg2MinMaxBodyRaw))
}
