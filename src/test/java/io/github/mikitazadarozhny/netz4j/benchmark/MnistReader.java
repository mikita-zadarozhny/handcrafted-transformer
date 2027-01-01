package io.github.mikitazadarozhny.netz4j.benchmark;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.FileInputStream;
import java.io.IOException;

public class MnistReader {

    public double[][][] loadImages(String filePath) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(filePath)))) {

            int magicNumber = dis.readInt(); // Expected: 2051
            if (magicNumber != 2051) {
                throw new IOException("Invalid magic number for MNIST images: " + magicNumber);
            }

            int numImages = dis.readInt();   // Expected: 60000 (train) or 10000 (test)
            int numRows = dis.readInt();     // Expected: 28
            int numCols = dis.readInt();     // Expected: 28

            double[][][] images = new double[numImages][numRows][numCols];

            for (int i = 0; i < numImages; i++) {
                for (int r = 0; r < numRows; r++) {
                    for (int c = 0; c < numCols; c++) {
                        // Read unsigned byte (0-255) and normalize to [0.0, 1.0]
                        images[i][r][c] = dis.readUnsignedByte() / 255.0f;
                    }
                }
            }
            return images;
        }
    }

    public int[] loadLabels(String filePath) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(filePath)))) {

            int magicNumber = dis.readInt(); // Expected: 2049
            if (magicNumber != 2049) {
                throw new IOException("Invalid magic number for MNIST labels: " + magicNumber);
            }

            int numLabels = dis.readInt();   // Expected: 60000 (train) or 10000 (test)
            int[] labels = new int[numLabels];

            for (int i = 0; i < numLabels; i++) {
                labels[i] = dis.readUnsignedByte();
            }
            return labels;
        }
    }
}
