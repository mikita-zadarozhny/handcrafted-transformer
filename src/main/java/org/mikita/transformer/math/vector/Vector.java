package org.mikita.transformer.math.vector;

import java.math.BigDecimal;
import java.util.Arrays;
import java.util.Objects;

public class Vector {

    private final int dimensions;
    private final BigDecimal[] values;

    private Vector(BigDecimal[] values) {
        this.dimensions = values.length;
        this.values = values.clone();
    }

    public static Vector of(BigDecimal[] values) {
        return new Vector(values);
    }

    public static Vector zeros(int dimensions) {
        return new Vector(createZeroArray(dimensions));
    }

    private static BigDecimal[] createZeroArray(int dimensions) {
        if (dimensions <= 0) {
            throw new IllegalArgumentException("Vector dimensions must be positive.");
        }
        BigDecimal[] zeros = new BigDecimal[dimensions];
        Arrays.fill(zeros, BigDecimal.ZERO);
        return zeros;
    }

    public int getDimensions() {
        return dimensions;
    }

    public Vector scaled(BigDecimal scalar) {
        if(scalar == null) {
            throw new IllegalArgumentException("Cannot multiply vector by null.");
        }

        BigDecimal[] result = new BigDecimal[values.length];

        for (int i = 0; i < dimensions; i++) {
            result[i] = values[i].multiply(scalar);
        }

        return new Vector(result);
    }

    public BigDecimal dotProduct(Vector vector) {
        if(dimensions != vector.dimensions) {
            throw new IllegalArgumentException("Cannot dot product for two vectors with different dimensionality.");
        }

        BigDecimal result = BigDecimal.ZERO;

        for (int i = 0; i < dimensions; i++) {
            BigDecimal multiplicationPart = values[i].multiply(vector.values[i]);
            result = result.add(multiplicationPart);
        }

        return result;
    }

    public Vector add(Vector vector) {
        if(dimensions != vector.dimensions) {
            throw new IllegalArgumentException("Cannot sum two vectors with different dimensionality.");
        }

        BigDecimal[] result = new BigDecimal[dimensions];

        for (int i = 0; i < dimensions; i++) {
            result[i] = values[i].add(vector.values[i]);
        }

        return new Vector(result);
    }

    @Override
    public boolean equals(Object o) {
        if (!(o instanceof Vector vector)) return false;
        return dimensions == vector.dimensions && Objects.deepEquals(values, vector.values);
    }

    @Override
    public int hashCode() {
        return Objects.hash(dimensions, Arrays.hashCode(values));
    }
}
