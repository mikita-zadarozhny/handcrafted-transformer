package org.mikita.transformer.math;

import java.math.BigDecimal;
import java.util.Arrays;

public abstract sealed class Vector<T extends Vector<T>> permits ColumnVector, RowVector {

    protected final int dimensions;
    protected final BigDecimal[] values;

    protected Vector(BigDecimal[] values) {
        this.dimensions = values.length;
        this.values = values.clone();
    }

    public int getDimensions() {
        return dimensions;
    }

    public T multiply(BigDecimal scalar) {
        if(scalar == null) {
            throw new IllegalArgumentException("Cannot multiply vector by null.");
        }

        BigDecimal[] result = new BigDecimal[values.length];

        for (int i = 0; i < dimensions; i++) {
            result[i] = values[i].multiply(scalar);
        }

        return create(result);
    }

    protected abstract T create(BigDecimal[] values);

    protected static BigDecimal[] createZeroArray(int dimensions) {
        if (dimensions <= 0) {
            throw new IllegalArgumentException("Vector dimensions must be positive.");
        }
        BigDecimal[] zeros = new BigDecimal[dimensions];
        Arrays.fill(zeros, BigDecimal.ZERO);
        return zeros;
    }
}
