package storage // import "gorgonia.org/tensor/internal/storage"

import (
	"reflect"
	"unsafe"
)

// Header is runtime representation of a slice. It's a cleaner version of reflect.SliceHeader.
// With this, we wouldn't need to keep the uintptr.
// This usually means additional pressure for the GC though, especially when passing around Headers
type Header struct {
	Raw []byte
}

// TypedLen returns the length of data as if it was a slice of type t
func (h *Header) TypedLen(t reflect.Type) int {
	return len(h.Raw) / int(t.Size())
}

func (h *Header) TypedCap(t reflect.Type) int {
	return cap(h.Raw) / int(t.Size())
}

// HasPointers reports whether values of type t contain pointers, such as strings. The garbage collector has to see
// these pointers, so the values cannot be stored in a []byte, or copied as bytes.
func HasPointers(t reflect.Type) bool {
	switch k := t.Kind(); {
	case k >= reflect.Bool && k <= reflect.Complex128:
		return false
	case k == reflect.Array:
		return t.Len() > 0 && HasPointers(t.Elem())
	case k == reflect.Struct:
		for i := 0; i < t.NumField(); i++ {
			if HasPointers(t.Field(i).Type) {
				return true
			}
		}
		return false
	}
	return true
}

// Make allocates memory for n values of type t.
func Make(t reflect.Type, n int) []byte {
	if !HasPointers(t) {
		return make([]byte, n*int(t.Size()))
	}
	return AsByteSlice(reflect.MakeSlice(reflect.SliceOf(t), n, n).Interface())
}

// CopyBytes copies values of type t from src to dst, and returns the number of bytes that were copied.
// Both have to start at the start of a value.
func CopyBytes(t reflect.Type, dst, src []byte) int {
	return NewCopier(t).Copy(dst, src)
}

// Copier copies values of one type. It checks the type once, so it is faster than CopyBytes for many small copies.
// It has to be created with NewCopier. The zero value panics, instead of hiding pointers from the garbage collector.
type Copier struct {
	t         reflect.Type
	plainData bool // there are no pointers in the values
}

// NewCopier returns a Copier of values of type t.
func NewCopier(t reflect.Type) Copier { return Copier{t: t, plainData: !HasPointers(t)} }

// Copy does the same as CopyBytes.
func (c Copier) Copy(dst, src []byte) int {
	if c.plainData {
		return copy(dst, src)
	}
	if c.t == nil {
		panic("Copier has no type. Create it with NewCopier")
	}
	return copyTyped(c.t, dst, src)
}

func copyTyped(t reflect.Type, dst, src []byte) int {
	return int(t.Size()) * reflect.Copy(typedSlice(t, dst), typedSlice(t, src))
}

// typedSlice returns the values of type t that are in raw, as a slice.
func typedSlice(t reflect.Type, raw []byte) reflect.Value {
	return reflect.SliceAt(t, unsafe.Pointer(unsafe.SliceData(raw)), len(raw)/int(t.Size()))
}

func Copy(t reflect.Type, dst, src *Header) int {
	copied := CopyBytes(t, dst.Raw, src.Raw)
	return copied / int(t.Size())
}

func CopySliced(t reflect.Type, dst *Header, dstart, dend int, src *Header, sstart, send int) int {
	dstBA := dst.Raw
	srcBA := src.Raw
	size := int(t.Size())

	ds := dstart * size
	de := dend * size
	ss := sstart * size
	se := send * size
	copied := CopyBytes(t, dstBA[ds:de], srcBA[ss:se])
	return copied / size
}

func SwapCopy(a, b *Header) {
	for i := range a.Raw {
		a.Raw[i], b.Raw[i] = b.Raw[i], a.Raw[i]
	}
}

func Fill(t reflect.Type, dst, src *Header) int {
	dstBA := dst.Raw
	srcBA := src.Raw
	size := int(t.Size())
	lenSrc := len(srcBA)
	copier := NewCopier(t)

	dstart := 0
	for {
		copied := copier.Copy(dstBA[dstart:], srcBA)
		dstart += copied
		if copied < lenSrc {
			break
		}
	}
	return dstart / size
}

func CopyIter(t reflect.Type, dst, src *Header, diter, siter Iterator) int {
	dstBA := dst.Raw
	srcBA := src.Raw
	size := int(t.Size())
	copier := NewCopier(t)

	var idx, jdx, i, j, count int
	var err error
	for {
		if idx, err = diter.Next(); err != nil {
			if err = handleNoOp(err); err != nil {
				panic(err)
			}
			break
		}
		if jdx, err = siter.Next(); err != nil {
			if err = handleNoOp(err); err != nil {
				panic(err)
			}
			break
		}
		i = idx * size
		j = jdx * size
		copier.Copy(dstBA[i:i+size], srcBA[j:j+size])
		// dstBA[i : i+size] = srcBA[j : j+size]
		count++
	}
	return count
}

// Element gets the pointer of ith element
func ElementAt(i int, base unsafe.Pointer, typeSize uintptr) unsafe.Pointer {
	return unsafe.Pointer(uintptr(base) + uintptr(i)*typeSize)
}

// AsByteSlice takes a slice of anything and returns a casted-as-byte-slice view of it.
// This function panics if input is not a slice.
func AsByteSlice(x interface{}) []byte {
	xV := reflect.ValueOf(x)
	xT := reflect.TypeOf(x).Elem() // expects a []T

	size := int(xT.Size())
	return unsafe.Slice((*byte)(xV.UnsafePointer()), xV.Cap()*size)[:xV.Len()*size]
}

func FromMemory(ptr uintptr, memsize uintptr) []byte {
	hdr := reflect.SliceHeader{
		Data: ptr,
		Len:  int(memsize),
		Cap:  int(memsize),
	}
	return *(*[]byte)(unsafe.Pointer(&hdr))
}
