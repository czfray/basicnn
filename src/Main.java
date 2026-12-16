import java.io.IOException;
import java.util.Arrays;

public class Main{
    public static void main(String[] args) throws IOException {
        ImageSet trainImages = new ImageSet("./mnist/train-images-idx3-ubyte", "./mnist/train-labels-idx1-ubyte");
        Image test = trainImages.getImage(30000);
        test.print();
        NeuronLayer layer = new NeuronLayer(28 * 28, 10);
        System.out.println(Arrays.toString(layer.calculateOutput(test.getData())));
    }
}