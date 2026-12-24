package tensor

import (
	"bytes"
	"encoding/gob"
	"fmt"
	"io"
	"reflect"
	"slices"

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

// GobDecode decodes a matrix. The matrix does not change if there is an error.
func (t *CS) GobDecode(p []byte) (err error) {
	decoder := gob.NewDecoder(bytes.NewBuffer(p))

	loaded := CS{e: t.e}
	var data interface{}
	for _, field := range []interface{}{&loaded.s, &loaded.o, &loaded.indices, &loaded.indptr, &data} {
		if err = decoder.Decode(field); err != nil {
			return err
		}
	}
	if reflect.ValueOf(data).Kind() != reflect.Slice {
		return errors.Errorf("Expected a slice of values. Got %T instead", data)
	}
	loaded.array = arrayFromSlice(data)
	if err = loaded.checkIndices(); err != nil {
		return errors.Wrap(err, "Invalid sparse matrix")
	}
	if loaded.e == nil {
		loaded.e = StdEng{}
	}
	*t = loaded
	return nil
}

// checkIndices checks that every value is at a coordinate of the matrix.
func (t *CS) checkIndices() error {
	if t.s.Dims() != 2 || t.s[0] < 0 || t.s[1] < 0 {
		return errors.Errorf("The shape is %v", t.s)
	}
	major, minor := t.s[0], t.s[1]
	if t.o.IsColMajor() {
		major, minor = minor, major
	}
	nnz := t.array.Len()
	if len(t.indices) != nnz || len(t.indptr) != major+1 || t.indptr[0] != 0 || t.indptr[major] != nnz {
		return errors.Errorf("There are %d values, but %d indices and %d pointers for shape %v", nnz, len(t.indices), len(t.indptr), t.s)
	}
	if !slices.IsSorted(t.indptr) {
		return errors.New("The pointers are not sorted")
	}
	for _, i := range t.indices {
		if i < 0 || i >= minor {
			return errors.Errorf("Index %d is outside of shape %v", i, t.s)
		}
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
