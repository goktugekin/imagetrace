from ince_v2 import refine, network, np, cv2
import io, sys

def main():
    net = network()
    best = -1
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as z:
        im = cv2.imdecode(z['im'], 129)
        for i in range(int(z['count'])):
            heat, conf, mass = refine(net, im, z[f'h{i}'], z[f'w{i}'])
            merit = conf * np.sqrt(min(mass, 15000) / 5000)
            if merit > best:
                best = merit
                result = heat
    buf = io.BytesIO()
    np.savez(buf, heat=result, score=best)
    sys.stdout.buffer.write(buf.getvalue())
if __name__ == '__main__':
    main()
