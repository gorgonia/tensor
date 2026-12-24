package tensor

import (
	"bytes"
	"encoding/gob"
	"fmt"
	"io"

	"github.com/pkg/errors"
)

func (t *CS) GobEncode() (p []byte, err error) {
	var buf bytes.Buffer
	encoder := gob.NewEncoder(&buf)

	if err = encoder.Encode(t.s); err != nil {
		return
	}

	if err = encoder.Encode(t.o); err != nil {
		return
	}

	if err = encoder.Encode(t.indices); err != nil {
		return
	}

	if err = encoder.Encode(t.indptr); err != nil {
		return
	}

	data := t.Data()
	if err = encoder.Encode(&data); err != nil {
		return
	}

	return buf.Bytes(), nil
}

func (t *CS) GobDecode(p []byte) (err error) {
	buf := bytes.NewBuffer(p)
	decoder := gob.NewDecoder(buf)

	var shape Shape
	if err = decoder.Decode(&shape); err != nil {
		return
	}
	t.s = shape

	var o DataOrder
	if err = decoder.Decode(&o); err != nil {
		return
	}
	t.o = o

	var indices []int
	if err = decoder.Decode(&indices); err != nil {
		return
	}
	t.indices = indices

	var indptr []int
	if err = decoder.Decode(&indptr); err != nil {
		return
	}
	t.indptr = indptr

	var data interface{}
	if err = decoder.Decode(&data); err != nil {
		return
	}
	t.array = arrayFromSlice(data)
	if t.e == nil {
		t.e = StdEng{}
	}
	return nil
}

func (t *CS) WriteNpy(w io.Writer) error { return errors.Errorf("Cannot write to Npy") }
func (t *CS) ReadNpy(r io.Reader) error  { return errors.Errorf("Cannot read from npy") }

// Format prints the shape, and the first values with their coordinates.
func (t *CS) Format(s fmt.State, c rune) {
	const maxPrinted = 10
	name := "CSR"
	if t.o.IsColMajor() {
		name = "CSC"
	}
	fmt.Fprintf(s, "%s %v [", name, t.s)
	xs, ys := t.coords()
	for i := range xs {
		if i > 0 {
			fmt.Fprint(s, ", ")
		}
		if i == maxPrinted {
			fmt.Fprint(s, "...")
			break
		}
		fmt.Fprintf(s, "(%d, %d): %v", xs[i], ys[i], t.Get(i))
	}
	fmt.Fprint(s, "]")
}

func (t *CS) String() string { return fmt.Sprintf("%v", t) }
