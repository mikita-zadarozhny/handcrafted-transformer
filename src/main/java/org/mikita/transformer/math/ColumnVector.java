package org.mikita.transformer.math;

import java.math.BigDecimal;

public final class ColumnVector extends Vector<ColumnVector> {

    private ColumnVector(BigDecimal[] values) {
        super(values);
    }

    public static ColumnVector of(BigDecimal[] values) {
        return new ColumnVector(values);
    }

    public static ColumnVector zeros(int dimensions) {
        return new ColumnVector(createZeroArray(dimensions));
    }

    @Override
    protected ColumnVector create(BigDecimal[] values) {
        return new ColumnVector(values);
    }

    public RowVector transpose() {
        return RowVector.of(values);
    }

    public ColumnVector add(ColumnVector columnVector) {
        if(dimensions != columnVector.dimensions) {
            throw new IllegalArgumentException("Cannot sum two vectors with different dimensionality.");
        }

        BigDecimal[] result = new BigDecimal[dimensions];

        for (int i = 0; i < dimensions; i++) {
            result[i] = values[i].add(columnVector.values[i]);
        }

        return create(result);
    }
}
