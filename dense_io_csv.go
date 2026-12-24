package tensor

import (
	"fmt"
	"io"
	"strconv"
)

// numberFormatter returns a function that appends the i-th element in memory to a slice, in the same format as "%v". It
// returns nil if the elements are not integers or floats.
func (t *Dense) numberFormatter() func(to []byte, i int) []byte {
	switch t.t {
	case Float64:
		return formatFloats(t.Float64s(), 64)
	case Float32:
		return formatFloats(t.Float32s(), 32)
	case Int:
		return formatInts(t.Ints())
	case Int8:
		return formatInts(t.Int8s())
	case Int16:
		return formatInts(t.Int16s())
	case Int32:
		return formatInts(t.Int32s())
	case Int64:
		return formatInts(t.Int64s())
	case Uint:
		return formatUints(t.Uints())
	case Uint8:
		return formatUints(t.Uint8s())
	case Uint16:
		return formatUints(t.Uint16s())
	case Uint32:
		return formatUints(t.Uint32s())
	case Uint64:
		return formatUints(t.Uint64s())
	}
	return nil
}

func formatFloats[T float32 | float64](data []T, bits int) func(to []byte, i int) []byte {
	return func(to []byte, i int) []byte { return strconv.AppendFloat(to, float64(data[i]), 'g', -1, bits) }
}

func formatInts[T int | int8 | int16 | int32 | int64](data []T) func(to []byte, i int) []byte {
	return func(to []byte, i int) []byte { return strconv.AppendInt(to, int64(data[i]), 10) }
}

func formatUints[T uint | uint8 | uint16 | uint32 | uint64](data []T) func(to []byte, i int) []byte {
	return func(to []byte, i int) []byte { return strconv.AppendUint(to, uint64(data[i]), 10) }
}

// writeNumbersCSV writes a matrix in the same format as csv.Writer. Numbers never need quotes.
func (t *Dense) writeNumbersCSV(w io.Writer, appendElement func(to []byte, i int) []byte) (err error) {
	const chunk = 64 << 10
	flush := func(buf []byte) error {
		n, err := w.Write(buf)
		if err == nil && n < len(buf) {
			return io.ErrShortWrite
		}
		return err
	}
	cols := t.Shape()[1]
	fill := fmt.Sprint(t.FillValue())
	buf := make([]byte, 0, chunk+256)
	var col int
	t.forEachRowMajor(func(i int) {
		if err != nil {
			return
		}
		if t.IsMasked() && t.mask[i] {
			buf = append(buf, fill...)
		} else {
			buf = appendElement(buf, i)
		}
		if col++; col < cols {
			buf = append(buf, ',')
		} else {
			buf = append(buf, '\n')
			col = 0
		}
		if len(buf) >= chunk {
			err = flush(buf)
			buf = buf[:0]
		}
	})
	if err == nil && len(buf) > 0 {
		err = flush(buf)
	}
	return err
}
