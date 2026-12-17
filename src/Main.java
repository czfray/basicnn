import java.io.IOException;
import java.util.concurrent.ThreadLocalRandom;

public class Main{
    public static void main(String[] args) throws IOException {
        ImageSet trainImages = new ImageSet("./mnist/train-images-idx3-ubyte", "./mnist/train-labels-idx1-ubyte");
        ImageSet testImages = new ImageSet("./mnist/t10k-images-idx3-ubyte", "./mnist/t10k-labels-idx1-ubyte");

        NumberVision nv = new NumberVision();
        nv.train(30, trainImages);
        nv.test(testImages);
    }
}