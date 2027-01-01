package io.github.mikitazadarozhny.netz4j.math.matrix;

import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

import java.util.Arrays;
import java.util.Objects;

public class Matrix {

    public static class BulkUpdate {

        private double[][] tmpValues;

        private BulkUpdate(Matrix matrix) {
            tmpValues = deepCopy(matrix.values);
        }

        public BulkUpdate set(int row, int column, double value) {
            if (tmpValues == null) {
                throw new IllegalStateException("Bulk update has already been applied.");
            }
            tmpValues[row][column] = value;
            return this;
        }

        public Matrix apply() {
            if (tmpValues == null) {
                throw new IllegalStateException("Bulk update has already been applied.");
            }
            Matrix result = new Matrix(tmpValues);
            tmpValues = null;
            return result;
        }
    }

    private final int rows;
    private final int columns;
    private final double[][] values;

    private Matrix(double[][] values) {
        this.rows = values.length;
        this.columns = values[0].length;
        this.values = values;
    }

    public static Matrix of(double[][] values) {
        Objects.requireNonNull(values, "Matrix cannot be null.");

        if (values.length == 0) {
            throw new IllegalArgumentException("Matrix cannot be empty.");
        }

        double[][] copy = deepCopy(values);

        return new Matrix(copy);
    }

    private static double[][] deepCopy(double[][] values) {
        int columns = -1;

        double[][] copy = null;

        for (int r = 0; r < values.length; r++) {
            if (values[r] == null) {
                throw new IllegalArgumentException("Row %d cannot be null.".formatted(r));
            }
            if (values[r].length == 0) {
                throw new IllegalArgumentException("Matrix rows cannot be empty.");
            }
            if (columns == -1) {
                columns = values[r].length;
                copy = new double[values.length][];
            } else if (values[r].length != columns) {
                throw new IllegalArgumentException(
                        "Jagged matrix is not allowed: expected %d columns, but row %d has %d."
                                .formatted(columns, r, values[r].length)
                );
            }

            copy[r] = values[r].clone();
        }

        return copy;
    }

    public static Matrix zeros(int rows, int columns) {
        if (rows <= 0 || columns <= 0) {
            throw new IllegalArgumentException("Matrix dimensions must be positive.");
        }

        return new Matrix(new double[rows][columns]);
    }

    public int getRows() {
        return rows;
    }

    public int getColumns() {
        return columns;
    }

    public double get(int row, int column) {
        return values[row][column];
    }

    public Matrix set(int i, int j, double value) {
        Matrix result = Matrix.of(values);
        result.values[i][j] = value;
        return result;
    }

    public Matrix scale(double scalar) {
        Matrix result = Matrix.zeros(rows, columns);

        for(int r = 0; r < rows; r++) {
            for(int c = 0; c < columns; c++) {
                result.values[r][c] = values[r][c] * scalar;
            }
        }

        return result;
    }

    public Matrix multiply(Matrix other) {
        validateMultiplication(other);

        int resultRows = rows;
        int resultColumns = other.columns;

        Matrix result = Matrix.zeros(resultRows, resultColumns);

        for(int r = 0; r < resultRows; r++) {
            for(int c = 0; c < resultColumns; c++) {
                double sum = 0d;
                for(int i = 0; i < columns; i++) {
                    sum += values[r][i] * other.values[i][c];
                }
                result.values[r][c] = sum;
            }
        }

        return result;
    }

    private void validateMultiplication(Matrix other) {
        Objects.requireNonNull(other, "Cannot multiply the matrix by null.");

        if(columns != other.rows) {
            throw new IllegalArgumentException(("Matrix with [%d x %d] size cannot be multiplied " +
                    "by a matrix with [%d x %d] size.").formatted(rows, columns, other.rows, other.columns));
        }
    }

    public Vector multiply(Vector other) {
        validateMultiplication(other);

        double[] result = new double[rows];

        for(int r = 0; r < rows; r++) {
            double sum = 0d;
            for(int c = 0; c < columns; c++) {
                sum += values[r][c] * other.get(c);
            }
            result[r] = sum;
        }

        return Vector.of(result);
    }

    private void validateMultiplication(Vector other) {
        Objects.requireNonNull(other, "Cannot multiply the matrix by null.");

        if(columns != other.getDimensions()) {
            throw new IllegalArgumentException(("Matrix with [%d x %d] size cannot be multiplied " +
                    "by a vector with %d dimensions.").formatted(rows, columns, other.getDimensions()));
        }
    }

    public Matrix add(Matrix other) {
        validateSameDimensions(other, "add", "to");

        Matrix result = Matrix.zeros(rows, columns);

        for(int r = 0; r < rows; r++) {
            for(int c = 0; c < columns; c++) {
                result.values[r][c] = values[r][c] + other.values[r][c];
            }
        }

        return result;
    }

    public Matrix subtract(Matrix other) {
        validateSameDimensions(other, "subtract", "from");

        Matrix result = Matrix.zeros(rows, columns);

        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) {
                result.values[r][c] = values[r][c] - other.values[r][c];
            }
        }

        return result;
    }

    private void validateSameDimensions(Matrix other, String action, String preposition) {
        Objects.requireNonNull(other, "Cannot %s null %s the matrix.".formatted(action, preposition));

        if (rows != other.rows || columns != other.columns) {
            throw new IllegalArgumentException(
                    "Cannot %s matrix with [%d x %d] size %s matrix with [%d x %d] size."
                            .formatted(action, other.rows, other.columns, preposition, rows, columns)
            );
        }
    }

    public Matrix transpose() {
        Matrix result = Matrix.zeros(columns, rows);

        for(int r = 0; r < rows; r++) {
            for(int c = 0; c < columns; c++) {
                result.values[c][r] = values[r][c];
            }
        }

        return result;
    }

    public BulkUpdate bulkUpdate() {
        return new BulkUpdate(this);
    }

    @Override
    public boolean equals(Object o) {
        if (!(o instanceof Matrix matrix)) return false;
        return rows == matrix.rows && columns == matrix.columns && Objects.deepEquals(values, matrix.values);
    }

    @Override
    public int hashCode() {
        return Objects.hash(rows, columns, Arrays.deepHashCode(values));
    }
}
