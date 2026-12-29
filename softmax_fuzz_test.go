package tensor

import (
	"encoding/binary"
	"math"
	"testing"
)

// FuzzSoftMaxNEON fuzzes float32 last-dimension SoftMax (ARM64 NEON fast path
// and generic fallback) with arbitrary float32 bit patterns, odd lengths, and
// multi-row shapes, comparing against a float64 reference.
func FuzzSoftMaxNEON(f *testing.F) {
	f.Add(uint8(1), []byte{0, 0, 0, 0, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0xff, 0, 0, 0xc0, 0x7f, 0, 0, 0x80, 0x7f})
	f.Add(uint8(3), []byte{0, 0, 0x80, 0xbf, 0, 0, 0x80, 0x3f, 0, 0, 0, 0, 0, 0, 0x40, 0x40, 0, 0, 0x80, 0x40, 0, 0, 0xa0, 0x40})
	f.Fuzz(func(t *testing.T, rowsByte uint8, data []byte) {
		nVals := len(data) / 4
		if nVals == 0 {
			return
		}
		if nVals > 256 {
			nVals = 256
		}
		rows := int(rowsByte)%4 + 1
		cols := nVals / rows
		if cols == 0 {
			rows = 1
			cols = nVals
		}
		total := rows * cols
		in := make([]float32, total)
		for i := 0; i < total; i++ {
			v := math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
			if !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) && math.Abs(float64(v)) > 1e6 {
				v = float32(math.Mod(float64(v), 200.0))
			}
			in[i] = v
		}

		outT, err := SoftMax(New(WithShape(rows, cols), WithBacking(append([]float32(nil), in...))), -1)
		if err != nil {
			t.Fatalf("SoftMax(%dx%d) error: %v", rows, cols, err)
		}
		got := outT.(*Dense).Float32s()

		for r := 0; r < rows; r++ {
			row := in[r*cols : (r+1)*cols]
			gRow := got[r*cols : (r+1)*cols]
			hasNaN, hasPosInf := false, false
			maxV := math.Inf(-1)
			for _, v := range row {
				fv := float64(v)
				if math.IsNaN(fv) {
					hasNaN = true
				} else if math.IsInf(fv, 1) {
					hasPosInf = true
				} else if fv > maxV {
					maxV = fv
				}
			}
			if hasNaN || hasPosInf || math.IsInf(maxV, -1) {
				for c := 0; c < cols; c++ {
					if !math.IsNaN(float64(gRow[c])) {
						t.Fatalf("row %d special %v: col %d = %v, want NaN", r, row, c, gRow[c])
					}
				}
				continue
			}
			ref := make([]float64, cols)
			var sum float64
			for c, v := range row {
				ref[c] = math.Exp(float64(v) - maxV)
				sum += ref[c]
			}
			for c := 0; c < cols; c++ {
				want := ref[c] / sum
				if math.IsInf(float64(row[c]), -1) && gRow[c] != 0 {
					t.Fatalf("row %d -Inf col %d = %g, want exact 0", r, c, gRow[c])
				}
				if math.Abs(float64(gRow[c])-want) > 1e-5 {
					t.Fatalf("row %d (%dx%d) col %d: want %g, got %g (row=%v)", r, rows, cols, c, want, gRow[c], row)
				}
			}
		}
	})
}
