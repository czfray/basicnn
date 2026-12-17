import java.io.DataInputStream;
import java.io.FileInputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.Collections;

public class ImageSet {

    private Image[] images;

    public ImageSet(String imageDataPath, String labelDataPath) throws IOException {
        DataInputStream imageData = new DataInputStream(new FileInputStream(imageDataPath));
        int type = imageData.readInt();
        int size = imageData.readInt();
        int rowNum = imageData.readInt();
        int colNum = imageData.readInt();

        DataInputStream labelData = new DataInputStream(new FileInputStream(labelDataPath));
        int ltype = labelData.readInt();
        int lsize = labelData.readInt();

        System.out.printf("Loading image set \"%s\" -> Type: %d, Size: %d, rows: %d, cols: %d (label: %d %d)%n",
                imageDataPath, type, size, rowNum, colNum, ltype, lsize);

        images = new Image[size];
        for (int i = 0; i < size; i++) {
            Image newImage = new Image(rowNum, colNum);
            for (int row = 0; row < rowNum; row++) {
                for (int col = 0; col < colNum; col++) {
                    newImage.setPixel(row, col, imageData.readUnsignedByte() / 255.0);
                }
            }
            newImage.setLabel(labelData.readUnsignedByte());
            images[i] = newImage;
            if (i % 128 == 0) System.out.printf("Loading \"%s\": %.2f%% (%d) %n", imageDataPath, i * 100.0 / size, i);
        }

        imageData.close();
        labelData.close();
    }

    public Image getImage(int i){
        return images[i];
    }

    public int getSize(){
        return images.length;
    }

    public void shuffle(){
        Collections.shuffle(Arrays.asList(images));
    }
}
