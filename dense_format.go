package tensor

import (
	"bytes"
	"fmt"
	"reflect"
	"strconv"
)

var fmtFlags = [...]rune{'+', '-', '#', ' ', '0'}
var fmtByte = []byte("%")
var precByte = []byte(".")
var newline = []byte("\n")

var (
	matFirstStart = []byte("⎡")
	matFirstEnd   = []byte("⎤\n")
	matLastStart  = []byte("⎣")
	matLastEnd    = []byte("⎦\n")
	rowStart      = []byte("⎢")
	rowEnd        = []byte("⎥\n")
	vecStart      = []byte("[")
	vecEnd        = []byte("]")
	colVecStart   = []byte("C[")
	rowVecStart   = []byte("R[")

	hElisionCompact = []byte("⋯ ")
	hElision        = []byte("... ")
	vElisionCompact = []byte("  ⋮  \n")
	vElision        = []byte(".\n.\n.\n")

	ufVec    = []byte("Vector")
	ufMat    = []byte("Matrix")
	ufTensor = []byte("Tensor-")

	hInvalid = []byte("--")

	inaccessible = []byte("Inaccessible data")
)

type fmtState struct {
	fmt.State

	buf                *bytes.Buffer
	pad                []byte
	hElision, vElision []byte

	meta bool
	flat bool
	ext  bool // extended (i.e no elision)
	comp bool // compact
	c    rune // c is here mainly for struct packing reasons

	w, p int // width and precision
	base int // used only for int/byte arrays

	rows, cols int
	pr, pc     int // printed row, printed col
}

func newFmtState(f fmt.State, c rune) *fmtState {
	retVal := &fmtState{
		State: f,
		buf:   new(bytes.Buffer),
		c:     c,

		meta:     f.Flag('+'),
		flat:     f.Flag('-'),
		ext:      f.Flag('#'),
		comp:     c == 's',
		hElision: hElision,
		vElision: vElision,
	}

	w, _ := f.Width()
	p, _ := f.Precision()
	retVal.w = w
	retVal.p = p
	return retVal
}

func (f *fmtState) originalFmt() string {
	buf := bytes.NewBuffer(fmtByte)
	for _, flag := range fmtFlags {
		if f.Flag(int(flag)) {
			buf.WriteRune(flag)
		}
	}

	// width
	if w, ok := f.Width(); ok {
		buf.WriteString(strconv.Itoa(w))
	}

	// precision
	if p, ok := f.Precision(); ok {
		buf.Write(precByte)
		buf.WriteString(strconv.Itoa(p))
	}

	buf.WriteRune(f.c)
	return buf.String()

}

func (f *fmtState) cleanFmt() string {
	buf := bytes.NewBuffer(fmtByte)

	// width
	if w, ok := f.Width(); ok {
		buf.WriteString(strconv.Itoa(w))
	}

	// precision
	if p, ok := f.Precision(); ok {
		buf.Write(precByte)
		buf.WriteString(strconv.Itoa(p))
	}

	buf.WriteRune(f.c)
	return buf.String()
}

// does the calculation for metadata
func (f *fmtState) populate(t *Dense) {
	switch {
	case t.IsVector():
		f.rows = 1
		f.cols = t.Size()
	case t.IsScalarEquiv():
		f.rows = 1
		f.cols = 1
	default:
		f.rows = t.Shape()[t.Dims()-2]
		f.cols = t.Shape()[t.Dims()-1]
	}

	switch {
	case f.flat && f.ext:
		f.pc = t.Shape().TotalSize()
	case f.flat && f.comp:
		f.pc = 5
		f.hElision = hElisionCompact
	case f.flat:
		f.pc = 10
	case f.ext:
		f.pc = f.cols
		f.pr = f.rows
	case f.comp:
		f.pc = MinInt(f.cols, 4)
		f.pr = MinInt(f.rows, 4)
		f.hElision = hElisionCompact
		f.vElision = vElisionCompact
	default:
		f.pc = MinInt(f.cols, 8)
		f.pr = MinInt(f.rows, 8)
	}

}

func (f *fmtState) acceptableRune(d *Dense) {
	if f.c == 'H' {
		f.meta = true
		return // accept H as header only
	}
	switch d.t.Kind() {
	case reflect.Float64:
		switch f.c {
		case 'f', 'e', 'E', 'G', 'b':
		default:
			f.c = 'g'
		}
	case reflect.Float32:
		switch f.c {
		case 'f', 'e', 'E', 'G', 'b':
		default:
			f.c = 'g'
		}
	case reflect.Int, reflect.Int64, reflect.Int32, reflect.Int16, reflect.Int8:
		switch f.c {
		case 'b':
			f.base = 2
		case 'd':
			f.base = 10
		case 'o':
			f.base = 8
		case 'x', 'X':
			f.base = 16
		default:
			f.base = 10
			f.c = 'd'
		}
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		switch f.c {
		case 'b':
			f.base = 2
		case 'd':
			f.base = 10
		case 'o':
			f.base = 8
		case 'x', 'X':
			f.base = 16
		default:
			f.base = 10
			f.c = 'd'
		}
	case reflect.Bool:
		f.c = 't'
	default:
		f.c = 'v'
	}
}

func (f *fmtState) calcWidth(d *Dense) {
	format := f.cleanFmt()
	f.w = 0
	it := newFlatIterator(&d.AP)
	for i, err := it.Next(); err == nil; i, err = it.Next() {
		if w := f.bufferValue(d, i, format); w > f.w {
			f.w = w
		}
		f.buf.Reset()
	}
}

// bufferValue writes the element at an index of the data to the buffer, and returns its width.
func (f *fmtState) bufferValue(d *Dense, i int, format string) int {
	var w int
	if d.IsMasked() && d.mask[i] {
		w, _ = fmt.Fprintf(f.buf, "%s", hInvalid)
	} else {
		w, _ = fmt.Fprintf(f.buf, format, d.Get(i))
	}
	return w
}

func (f *fmtState) makePad() {
	f.pad = make([]byte, MaxInt(f.w, 2))
	for i := range f.pad {
		f.pad[i] = ' '
	}
}

func (f *fmtState) writeHElision() {
	f.Write(f.hElision)
}

func (f *fmtState) writeVElision() {
	f.Write(f.vElision)
}

// Format implements fmt.Formatter. Formatting can be controlled with verbs and flags. All default Go verbs are supported and work as expected.
// By default, only 8 columns and rows are printed (the first and the last 4 columns and rows, while the middle columns and rows are ellided)
// Special flags are:
// 		'-' for printing a flat array of values
//		'+' for printing extra metadata before printing the tensor (it prints shape, stride and type, which are useful for debugging)
//		'#' for printing the full tensor - there are no elisions. Overrides the 's' verb
//
// Special care also needs be taken for the verb 's' - it prints a super compressed version of the tensor, only printing 4 cols and 4 rows.
func (t *Dense) Format(s fmt.State, c rune) {
	if c == 'i' {
		fmt.Fprintf(s, "INFO:\n\tAP:  %v\n\tOLD: %v\n\tTRANS %v\n\tENGINE: %T\n", t.AP, t.old, t.transposeWith, t.e)
		return
	}

	f := newFmtState(s, c)
	if t.IsScalar() {
		switch {
		case !t.IsNativelyAccessible():
			f.Write(inaccessible)
		case t.IsMasked() && t.mask[0]:
			f.Write(hInvalid)
		default:
			fmt.Fprintf(f, f.originalFmt(), t.Get(0))
		}
		return
	}

	f.acceptableRune(t)
	f.populate(t)

	if f.meta {
		switch {
		case t.IsVector():
			f.Write(ufVec)
		case t.Dims() == 2:
			f.Write(ufMat)
		default:
			f.Write(ufTensor)
			fmt.Fprintf(f, "%d", t.Dims())
		}
		fmt.Fprintf(f, " %v %v\n", t.Shape(), t.Strides())
	}

	if f.c == 'H' {
		return
	}

	if !t.IsNativelyAccessible() {
		f.Write(inaccessible)
		return
	}

	if t.Shape().TotalSize() == 0 {
		fmt.Fprint(f, "[]")
		return
	}

	f.calcWidth(t)
	f.makePad()
	format := f.cleanFmt()

	// the elements are in row major order for all layouts
	it := newFlatIterator(&t.AP)

	if f.flat {
		size := t.Shape().TotalSize()
		f.Write(vecStart)
		for i := 0; i < f.pc && i < size; i++ {
			next, err := it.Next()
			if err != nil {
				break
			}
			f.bufferValue(t, next, format)
			f.Write(f.buf.Bytes())
			f.buf.Reset()
			if !f.ext || i < size-1 {
				f.Write(f.pad[:1])
			}
		}
		if f.pc < size {
			f.writeHElision()
		}
		f.Write(vecEnd)
		return
	}

	// standard stuff
	firstRow := true
	firstVal := true
	i := -1
	for next, err := it.Next(); err == nil; next, err = it.Next() {
		i++
		col := i % f.cols
		row := i / f.cols % f.rows
		if f.rows > f.pr && row >= f.pr/2 && row < f.rows-f.pr/2 {
			continue
		}

		if firstVal {
			if firstRow {
				switch {
				case t.IsColVec():
					f.Write(colVecStart)
				case t.IsRowVec():
					f.Write(rowVecStart)
				case t.IsVector():
					f.Write(vecStart)
				case t.IsScalarEquiv():
					for i := 0; i < t.Dims(); i++ {
						f.Write(vecStart)
					}
				default:
					f.Write(matFirstStart)
				}

			} else {
				if row == f.rows-1 {
					f.Write(matLastStart)
				} else {
					f.Write(rowStart)
				}
			}
			firstVal = false
		}

		// actual printing of the value
		if f.cols <= f.pc || (col < f.pc/2 || (col >= f.cols-f.pc/2)) {
			w := f.bufferValue(t, next, format)
			f.Write(f.pad[:f.w-w]) // prepad
			f.Write(f.buf.Bytes()) // write

			if col < f.cols-1 { // pad with a space
				f.Write(f.pad[:2])
			}
			f.buf.Reset()
		} else if col == f.pc/2 {
			f.writeHElision()
		}

		// done printing
		// check for end of rows
		if col == f.cols-1 {
			eom := row == f.rows-1
			switch {
			case t.IsVector():
				f.Write(vecEnd)
				return
			case t.IsScalarEquiv():
				for i := 0; i < t.Dims(); i++ {
					f.Write(vecEnd)
				}
				return
			case firstRow:
				f.Write(matFirstEnd)
			case eom:
				f.Write(matLastEnd)
				if t.IsMatrix() {
					return
				}

				// one newline for every dimension above 2
				for i := t.Dims(); i > 2; i-- {
					f.Write(newline)
				}

			default:
				f.Write(rowEnd)
			}

			if firstRow {
				firstRow = false
			}

			if eom {
				firstRow = true
			}

			firstVal = true

			// figure out elision
			if f.rows > f.pr && row+1 == f.pr/2 {
				f.writeVElision()
			}
		}
	}
}
