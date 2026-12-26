//! GPU time of the splat stages, printed with the other `IGV_TIMING` lines. Absent unless that variable is set.

const STAGES: [&str; 3] = ["sort", "draw", "composite"];

pub(crate) struct Timer {
    set: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    read: wgpu::Buffer,
    /// Nanoseconds per tick.
    period: f32,
    /// Stages recorded in this frame.
    used: [bool; STAGES.len()],
}

impl Timer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if std::env::var_os("IGV_TIMING").is_none() || !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("splat timer"),
                // Resolves start at multiples of 256 bytes.
                size: STAGES.len() as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("splat timer"),
                ty: wgpu::QueryType::Timestamp,
                count: STAGES.len() as u32 * 2,
            }),
            resolved: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::MAP_READ),
            period: queue.get_timestamp_period(),
            used: Default::default(),
        })
    }

    pub fn compute(&mut self, stage: usize) -> wgpu::ComputePassTimestampWrites<'_> {
        self.used[stage] = true;
        let i = stage as u32 * 2;
        wgpu::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        }
    }

    /// `first` and `last` say whether the pass begins and ends the stage.
    pub fn render(&mut self, stage: usize, first: bool, last: bool) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.used[stage] = true;
        let i = stage as u32 * 2;
        (first || last).then_some(wgpu::RenderPassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: first.then_some(i),
            end_of_pass_write_index: last.then_some(i + 1),
        })
    }

    /// Record the copy of this frame's times, after its last stage.
    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        for (s, _) in self.used.iter().enumerate().filter(|(_, u)| **u) {
            let q = s as u32 * 2;
            enc.resolve_query_set(&self.set, q..q + 2, &self.resolved, s as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT);
        }
        enc.copy_buffer_to_buffer(&self.resolved, 0, &self.read, 0, self.read.size());
    }

    /// Print the times of a frame whose commands have been submitted; waits for them.
    pub fn report(&mut self, device: &wgpu::Device) {
        let used = std::mem::take(&mut self.used);
        if !used.contains(&true) {
            return;
        }
        self.read.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        device.poll(wgpu::Maintain::Wait);
        let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&self.read.slice(..).get_mapped_range());
        self.read.unmap();
        let step = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT as usize / 8;
        let line: Vec<String> = (0..STAGES.len())
            .filter(|&s| used[s])
            .map(|s| {
                let ns = ticks[s * step + 1].saturating_sub(ticks[s * step]) as f64 * f64::from(self.period);
                format!("{} {:.2}", STAGES[s], ns / 1e6)
            })
            .collect();
        eprintln!("igv timing: splat GPU ms: {}", line.join(", "));
    }
}
