import java.io.IOException;

public class Main{
    public static void main(String[] args) throws IOException {
        ImageSet trainImages = new ImageSet("./mnist/train-images-idx3-ubyte", "./mnist/train-labels-idx1-ubyte");
        trainImages.getImage(30000).print();
    }
}