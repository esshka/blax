// Compares the shaders from `bench.shaders.main` with MPSMatrixMultiplication, in turns.
// Shows the median time on the GPU, without copies and without the start of the command.
import Foundation
import Metal
import MetalPerformanceShaders

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!

/// The same rule as `in_memory` in msl.blood: long rows start at a multiple of 8 numbers.
func rowStep(_ cols: Int) -> Int { cols >= 64 ? (cols + 7) / 8 * 8 : cols }

func matrix(_ rows: Int, _ cols: Int, step: Int) -> MTLBuffer {
    let buffer = device.makeBuffer(length: rows * step * 4, options: .storageModeShared)!
    let numbers = buffer.contents().bindMemory(to: Float.self, capacity: rows * step)
    for r in 0..<rows {
        for c in 0..<cols { numbers[r * step + c] = Float((r * cols + c) * 37 % 1009) / 1009 - 0.5 }
    }
    return buffer
}

func gpuTime(_ encode: (MTLCommandBuffer) -> Void) -> Double {
    let commands = queue.makeCommandBuffer()!
    encode(commands)
    commands.commit()
    commands.waitUntilCompleted()
    if let error = commands.error { fatalError("\(error)") }
    return commands.gpuEndTime - commands.gpuStartTime
}

func median(_ times: [Double]) -> Double { times.sorted()[times.count / 2] * 1000 }

struct Shader {
    let path: String
    let rows, inner, cols, tiles: Int

    /// The file name is `<rows>_<inner>_<cols>_<tiles>.metal`.
    init(folder: String, file: String) {
        let sizes = file.dropLast(".metal".count).split(separator: "_").map { Int($0)! }
        path = folder + "/" + file
        (rows, inner, cols, tiles) = (sizes[0], sizes[1], sizes[2], sizes[3])
    }

    var steps: Int { rows * inner * cols }
}

let folder = CommandLine.arguments[1]
let files = try FileManager.default.contentsOfDirectory(atPath: folder)
let shaders = files.map { Shader(folder: folder, file: $0) }.sorted { $0.steps < $1.steps }

print("size                 blax ms    MPS ms   MPS / blax   largest difference")
for shader in shaders {
    let (rows, inner, cols, tiles) = (shader.rows, shader.inner, shader.cols, shader.tiles)
    let source = try String(contentsOfFile: shader.path, encoding: .utf8)
    let function = try device.makeLibrary(source: source, options: nil).makeFunction(name: "k0")!
    let pipeline = try device.makeComputePipelineState(function: function)
    let left = matrix(rows, inner, step: rowStep(inner)), right = matrix(inner, cols, step: rowStep(cols))
    let ours = matrix(rows, cols, step: rowStep(cols))

    func descriptor(_ r: Int, _ c: Int) -> MPSMatrixDescriptor {
        MPSMatrixDescriptor(rows: r, columns: c, rowBytes: c * 4, dataType: .float32)
    }
    let mpsLeft = MPSMatrix(buffer: matrix(rows, inner, step: inner), descriptor: descriptor(rows, inner))
    let mpsRight = MPSMatrix(buffer: matrix(inner, cols, step: cols), descriptor: descriptor(inner, cols))
    let mpsOut = MPSMatrix(buffer: matrix(rows, cols, step: cols), descriptor: descriptor(rows, cols))
    let product = MPSMatrixMultiplication(
        device: device, transposeLeft: false, transposeRight: false,
        resultRows: rows, resultColumns: cols, interiorColumns: inner, alpha: 1, beta: 0)

    func runMps(_ commands: MTLCommandBuffer) {
        product.encode(commandBuffer: commands, leftMatrix: mpsLeft, rightMatrix: mpsRight, resultMatrix: mpsOut)
    }
    func runOurs(_ commands: MTLCommandBuffer) {
        let encoder = commands.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(ours, offset: 0, index: 0)
        encoder.setBuffer(left, offset: 0, index: 1)
        encoder.setBuffer(right, offset: 0, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: tiles, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    // The GPU raises its clock only after some work.
    for _ in 0..<30 { _ = gpuTime(runMps) }
    var ourTimes: [Double] = [], mpsTimes: [Double] = []
    for _ in 0..<(shader.steps > 1 << 33 ? 12 : 40) {
        mpsTimes.append(gpuTime(runMps))
        ourTimes.append(gpuTime(runOurs))
    }

    let a = ours.contents().assumingMemoryBound(to: Float.self)
    let b = mpsOut.data.contents().assumingMemoryBound(to: Float.self)
    var difference: Float = 0
    for r in 0..<rows {
        for c in 0..<cols { difference = max(difference, abs(a[r * rowStep(cols) + c] - b[r * cols + c])) }
    }
    let name = "\(rows)x\(inner)x\(cols)".padding(toLength: 18, withPad: " ", startingAt: 0)
    let (x, y) = (median(ourTimes), median(mpsTimes))
    print(name, String(format: "%9.3f %9.3f %9.2f %15.2g", x, y, y / x, difference))
}
