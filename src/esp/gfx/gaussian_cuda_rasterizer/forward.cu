/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

 #include <cstdint>
 #include "forward.h"
 #include "auxiliary.h"
 #include <cooperative_groups.h>
 #include <cooperative_groups/reduce.h>
 namespace cg = cooperative_groups;
 
 // Forward method for converting the input spherical harmonics
 // coefficients of each Gaussian to a simple RGB color.
 __device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, bool* clamped)
 {
	 // The implementation is loosely based on code for 
	 // "Differentiable Point-Based Radiance Fields for 
	 // Efficient View Synthesis" by Zhang et al. (2022)
	// Avoid GLM arithmetic that calls host-only standard-library functors
	// with some CUDA/GLM combinations. The SH basis and layout are unchanged.
	const float dx = means[idx].x - campos.x;
	const float dy = means[idx].y - campos.y;
	const float dz = means[idx].z - campos.z;
	const float length = sqrtf(dx * dx + dy * dy + dz * dz);
	const float x = dx / length, y = dy / length, z = dz / length;
	const float xx = x * x, yy = y * y, zz = z * z;
	const float xy = x * y, yz = y * z, xz = x * z;
	const float* sh = shs + 3 * idx * max_coeffs;
	float color[3];
	for (int channel = 0; channel < 3; ++channel)
	{
		float result = SH_C0 * sh[channel];
 
	 if (deg > 0)
	 {
		result = result - SH_C1 * y * sh[3 + channel]
			+ SH_C1 * z * sh[6 + channel] - SH_C1 * x * sh[9 + channel];
 
		 if (deg > 1)
		 {
			 result = result +
				SH_C2[0] * xy * sh[12 + channel] +
				SH_C2[1] * yz * sh[15 + channel] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[18 + channel] +
				SH_C2[3] * xz * sh[21 + channel] +
				SH_C2[4] * (xx - yy) * sh[24 + channel];
 
			 if (deg > 2)
			 {
				 result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[27 + channel] +
					SH_C3[1] * xy * z * sh[30 + channel] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[33 + channel] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[36 + channel] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[39 + channel] +
					SH_C3[5] * z * (xx - yy) * sh[42 + channel] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[45 + channel];
			 }
		 }
	 }
		result += 0.5f;
		clamped[3 * idx + channel] = result < 0.0f;
		color[channel] = result < 0.0f ? 0.0f : result;
	}
	glm::vec3 result;
	result.x = color[0]; result.y = color[1]; result.z = color[2];
	return result;
 }
 
 // Forward version of 2D covariance matrix computation
 __device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* cov3D, const float* viewmatrix)
 {
	 // The following models the steps outlined by equations 29
	 // and 31 in "EWA Splatting" (Zwicker et al., 2002). 
	 // Additionally considers aspect / scaling of viewport.
	 // Transposes used to account for row-/column-major conventions.
	 float3 t = transformPoint4x3(mean, viewmatrix);
 
	 const float limx = 1.3f * tan_fovx;
	 const float limy = 1.3f * tan_fovy;
	 const float txtz = t.x / t.z;
	 const float tytz = t.y / t.z;
	 t.x = min(limx, max(-limx, txtz)) * t.z;
	 t.y = min(limy, max(-limy, tytz)) * t.z;
 
	const float inv_z = 1.0f / t.z;
	const float j00 = focal_x * inv_z;
	const float j02 = -focal_x * (t.x * inv_z) * inv_z;
	const float j11 = focal_y * inv_z;
	const float j12 = -focal_y * (t.y * inv_z) * inv_z;

	// The matrices in the original GLM expression are column-major. Compute
	// only the first two columns of T = W * J, including perspective terms.
	const float t00 = viewmatrix[0] * j00 + viewmatrix[2] * j02;
	const float t10 = viewmatrix[4] * j00 + viewmatrix[6] * j02;
	const float t20 = viewmatrix[8] * j00 + viewmatrix[10] * j02;
	const float t01 = viewmatrix[1] * j11 + viewmatrix[2] * j12;
	const float t11 = viewmatrix[5] * j11 + viewmatrix[6] * j12;
	const float t21 = viewmatrix[9] * j11 + viewmatrix[10] * j12;

	const float v00 = cov3D[0];
	const float v01 = cov3D[1];
	const float v02 = cov3D[2];
	const float v11 = cov3D[3];
	const float v12 = cov3D[4];
	const float v22 = cov3D[5];

	const float vt00 = v00 * t00 + v01 * t10 + v02 * t20;
	const float vt01 = v00 * t01 + v01 * t11 + v02 * t21;
	const float vt10 = v01 * t00 + v11 * t10 + v12 * t20;
	const float vt11 = v01 * t01 + v11 * t11 + v12 * t21;
	const float vt20 = v02 * t00 + v12 * t10 + v22 * t20;
	const float vt21 = v02 * t01 + v12 * t11 + v22 * t21;

	const float cov00 = t00 * vt00 + t10 * vt10 + t20 * vt20;
	const float cov01 = t00 * vt01 + t10 * vt11 + t20 * vt21;
	const float cov11 = t01 * vt01 + t11 * vt11 + t21 * vt21;
	return {cov00, cov01, cov11};
 }
 
 // Forward method for converting scale and rotation properties of each
 // Gaussian to a 3D covariance matrix in world space. Also takes care
 // of quaternion normalization.
 __device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
 {
	 // Normalize quaternion to get valid rotation
	 glm::vec4 q = rot;// / glm::length(rot);
	 float r = q.x;
	 float x = q.y;
	 float y = q.z;
	 float z = q.w;
 
	// GLM's constructor takes columns, so keep this scalar expansion in the
	// same orientation as the original R and evaluate Sigma = transpose(M) * M.
	const float r00 = 1.f - 2.f * (y * y + z * z);
	const float r01 = 2.f * (x * y + r * z);
	const float r02 = 2.f * (x * z - r * y);
	const float r10 = 2.f * (x * y - r * z);
	const float r11 = 1.f - 2.f * (x * x + z * z);
	const float r12 = 2.f * (y * z + r * x);
	const float r20 = 2.f * (x * z + r * y);
	const float r21 = 2.f * (y * z - r * x);
	const float r22 = 1.f - 2.f * (x * x + y * y);

	const float sx = mod * scale.x;
	const float sy = mod * scale.y;
	const float sz = mod * scale.z;
	const float m00 = sx * r00, m01 = sx * r01, m02 = sx * r02;
	const float m10 = sy * r10, m11 = sy * r11, m12 = sy * r12;
	const float m20 = sz * r20, m21 = sz * r21, m22 = sz * r22;

	cov3D[0] = m00 * m00 + m10 * m10 + m20 * m20;
	cov3D[1] = m00 * m01 + m10 * m11 + m20 * m21;
	cov3D[2] = m00 * m02 + m10 * m12 + m20 * m22;
	cov3D[3] = m01 * m01 + m11 * m11 + m21 * m21;
	cov3D[4] = m01 * m02 + m11 * m12 + m21 * m22;
	cov3D[5] = m02 * m02 + m12 * m12 + m22 * m22;
 }
 
 // Perform initial steps for each Gaussian prior to rasterization.
 template<int C>
 __global__ void preprocessCUDA(int P, int D, int M,
	 const float* orig_points,
	 const glm::vec3* scales,
	 const float scale_modifier,
	 const glm::vec4* rotations,
	 const float* opacities,
	 const float* shs,
	 bool* clamped,
	 const float* cov3D_precomp,
	 const float* colors_precomp,
	 const float* viewmatrix,
	 const float* projmatrix,
	 const glm::vec3* cam_pos,
	 const int W, int H,
	 const float tan_fovx, float tan_fovy,
	 const float focal_x, float focal_y,
	 int* radii,
	 float2* points_xy_image,
	 float* depths,
	 float* cov3Ds,
	 float* rgb,
	 float4* conic_opacity,
	 const dim3 grid,
	 uint32_t* tiles_touched,
	 bool prefiltered,
	 bool antialiasing)
 {
	 auto idx = cg::this_grid().thread_rank();
	 if (idx >= P)
		 return;
 
	 // Initialize radius and touched tiles to 0. If this isn't changed,
	 // this Gaussian will not be processed further.
	 radii[idx] = 0;
	 tiles_touched[idx] = 0;
 
	 // Perform near culling, quit if outside.
	 float3 p_view;
	 if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		 return;
 
	 // Transform point by projecting
	 float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	 float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	 float p_w = 1.0f / (p_hom.w + 0.0000001f);
	 float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
 
	 // If 3D covariance matrix is precomputed, use it, otherwise compute
	 // from scaling and rotation parameters. 
	 const float* cov3D;
	 if (cov3D_precomp != nullptr)
	 {
		 cov3D = cov3D_precomp + idx * 6;
	 }
	 else
	 {
		 computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		 cov3D = cov3Ds + idx * 6;
	 }
 
	 // Compute 2D screen-space covariance matrix
	 float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);
 
	 constexpr float h_var = 0.3f;
	 const float det_cov = cov.x * cov.z - cov.y * cov.y;
	 cov.x += h_var;
	 cov.z += h_var;
	 const float det_cov_plus_h_cov = cov.x * cov.z - cov.y * cov.y;
	 float h_convolution_scaling = 1.0f;
 
	 if(antialiasing)
		 h_convolution_scaling = sqrt(max(0.000025f, det_cov / det_cov_plus_h_cov)); // max for numerical stability
 
	 // Invert covariance (EWA algorithm)
	 const float det = det_cov_plus_h_cov;
 
	 if (det == 0.0f)
		 return;
	 float det_inv = 1.f / det;
	 float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };
 
	 // Compute extent in screen space (by finding eigenvalues of
	 // 2D covariance matrix). Use extent to compute a bounding rectangle
	 // of screen-space tiles that this Gaussian overlaps with. Quit if
	 // rectangle covers 0 tiles. 
	 float mid = 0.5f * (cov.x + cov.z);
	 float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	 float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	 float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
	 float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
	 uint2 rect_min, rect_max;
	 getRect(point_image, my_radius, rect_min, rect_max, grid);
	 if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		 return;
 
	 // If colors have been precomputed, use them, otherwise convert
	 // spherical harmonics coefficients to RGB color.
	 // Skip color computation if rgb buffer is nullptr (depth-only rendering)
	 if (colors_precomp == nullptr && rgb != nullptr)
	 {
		 glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped);
		 rgb[idx * C + 0] = result.x;
		 rgb[idx * C + 1] = result.y;
		 rgb[idx * C + 2] = result.z;
	 }
 
	 // Store some useful helper data for the next steps.
	 depths[idx] = p_view.z;
	 radii[idx] = my_radius;
	 points_xy_image[idx] = point_image;
	 // Inverse 2D covariance and opacity neatly pack into one float4
	 float opacity = opacities[idx];
 
 
	 conic_opacity[idx] = { conic.x, conic.y, conic.z, opacity * h_convolution_scaling };
 
 
	 tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
 }
 
 // Main rasterization method. Collaboratively works on one tile per
 // block, each thread treats one pixel. Alternates between fetching 
 // and rasterizing data.
 template <uint32_t CHANNELS>
 __global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
 renderCUDA(
	 const uint2* __restrict__ ranges,
	 const uint32_t* __restrict__ point_list,
	 int W, int H,
	 const float2* __restrict__ points_xy_image,
	 const float* __restrict__ features,
	 const float4* __restrict__ conic_opacity,
	 float* __restrict__ final_T,
	 float* __restrict__ out_alpha,
	 uint32_t* __restrict__ n_contrib,
	 const float* __restrict__ bg_color,
	 float* __restrict__ out_color,
	 const float* __restrict__ depths,
	 float* __restrict__ invdepth)
 {
	 // Identify current tile and associated min/max pixel range.
	 auto block = cg::this_thread_block();
	 uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	 uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	 uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	 uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	 uint32_t pix_id = W * pix.y + pix.x;
	 float2 pixf = { (float)pix.x, (float)pix.y };
 
	 // Check if this thread is associated with a valid pixel or outside.
	 bool inside = pix.x < W&& pix.y < H;
	 // Done threads can help with fetching, but don't rasterize
	 bool done = !inside;
 
	 // Load start/end range of IDs to process in bit sorted list.
	 uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	 const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	 int toDo = range.y - range.x;
 
	 // Allocate storage for batches of collectively fetched data.
	 __shared__ int collected_id[BLOCK_SIZE];
	 __shared__ float2 collected_xy[BLOCK_SIZE];
	 __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
 
	 // Initialize helper variables
	 float T = 1.0f;
	 uint32_t contributor = 0;
	 uint32_t last_contributor = 0;
	 float C[CHANNELS] = { 0 };

	 float expected_depth = 0.0f;
	 float weight = 0.0f;
	 const bool track_weight = (invdepth != nullptr) || (out_alpha != nullptr);
 
	 // Iterate over batches until all done or range is complete
	 for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	 {
		 // End if entire block votes that it is done rasterizing
		 int num_done = __syncthreads_count(done);
		 if (num_done == BLOCK_SIZE)
			 break;
 
		 // Collectively fetch per-Gaussian data from global to shared
		 int progress = i * BLOCK_SIZE + block.thread_rank();
		 if (range.x + progress < range.y)
		 {
			 int coll_id = point_list[range.x + progress];
			 collected_id[block.thread_rank()] = coll_id;
			 collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			 collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		 }
		 block.sync();
 
		 // Iterate over current batch
		 for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		 {
			 // Keep track of current position in range
			 contributor++;
 
			 // Resample using conic matrix (cf. "Surface 
			 // Splatting" by Zwicker et al., 2001)
			 float2 xy = collected_xy[j];
			 float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			 float4 con_o = collected_conic_opacity[j];
			 float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			 if (power > 0.0f)
				 continue;
 
			 // Eq. (2) from 3D Gaussian splatting paper.
			 // Obtain alpha by multiplying with Gaussian opacity
			 // and its exponential falloff from mean.
			 // Avoid numerical instabilities (see paper appendix). 
			 float alpha = min(0.99f, con_o.w * exp(power));
			 if (alpha < 1.0f / 255.0f)
				 continue;
			 float test_T = T * (1 - alpha);
			 if (test_T < 0.0001f)
			 {
				 done = true;
				 continue;
			 }
 
			 // Eq. (3) from 3D Gaussian splatting paper.
			 // Only accumulate color if out_color is not nullptr
			 if (out_color != nullptr)
			 {
				 for (int ch = 0; ch < CHANNELS; ch++)
					 C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;
			 }
 
			 // Accumulate alpha-weighted depth and total alpha if requested
			 if (track_weight) {
				 float w = alpha * T;
				 if (invdepth) {
					 expected_depth += depths[collected_id[j]] * w;
				 }
				 weight += w;
			 }
 
			 T = test_T;
 
			 // Keep track of last range entry to update this
			 // pixel.
			 last_contributor = contributor;
		 }
	 }
 
	 // All threads that treat valid pixel write out their final
	 // rendering data to the frame and auxiliary buffers.
	 if (inside)
	 {
		 final_T[pix_id] = T;
		 n_contrib[pix_id] = last_contributor;
		 
		 // Only write color output if out_color is not nullptr
		 if (out_color != nullptr)
		 {
			 for (int ch = 0; ch < CHANNELS; ch++)
				 out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
		 }
 
		 // Only write depth output if invdepth is not nullptr
		 if (invdepth) {
			 invdepth[pix_id] =
				 (weight > 0.0f) ? (expected_depth / weight) : 0.0f;
		 }
		 if (out_alpha) {
			 out_alpha[pix_id] = weight;
		 }
	 }
 }
 
 void FORWARD::render(
	 const dim3 grid, dim3 block,
	 const uint2* ranges,
	 const uint32_t* point_list,
	 int W, int H,
	 const float2* means2D,
	 const float* colors,
	 const float4* conic_opacity,
	 float* final_T,
	 float* out_alpha,
	 uint32_t* n_contrib,
	 const float* bg_color,
	 float* out_color,
	 float* depths,
	 float* depth)
 {
	 renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		 ranges,
		 point_list,
		 W, H,
		 means2D,
		 colors,
		 conic_opacity,
		 final_T,
		 out_alpha,
		 n_contrib,
		 bg_color,
		 out_color,
		 depths, 
		 depth);
 }
 
 void FORWARD::preprocess(int P, int D, int M,
	 const float* means3D,
	 const glm::vec3* scales,
	 const float scale_modifier,
	 const glm::vec4* rotations,
	 const float* opacities,
	 const float* shs,
	 bool* clamped,
	 const float* cov3D_precomp,
	 const float* colors_precomp,
	 const float* viewmatrix,
	 const float* projmatrix,
	 const glm::vec3* cam_pos,
	 const int W, int H,
	 const float focal_x, float focal_y,
	 const float tan_fovx, float tan_fovy,
	 int* radii,
	 float2* means2D,
	 float* depths,
	 float* cov3Ds,
	 float* rgb,
	 float4* conic_opacity,
	 const dim3 grid,
	 uint32_t* tiles_touched,
	 bool prefiltered,
	 bool antialiasing)
 {
	 preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		 P, D, M,
		 means3D,
		 scales,
		 scale_modifier,
		 rotations,
		 opacities,
		 shs,
		 clamped,
		 cov3D_precomp,
		 colors_precomp,
		 viewmatrix, 
		 projmatrix,
		 cam_pos,
		 W, H,
		 tan_fovx, tan_fovy,
		 focal_x, focal_y,
		 radii,
		 means2D,
		 depths,
		 cov3Ds,
		 rgb,
		 conic_opacity,
		 grid,
		 tiles_touched,
		 prefiltered,
		 antialiasing
		 );
 }
