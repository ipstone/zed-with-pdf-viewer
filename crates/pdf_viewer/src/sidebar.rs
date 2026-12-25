//! Sidebar state, thumbnail cache, and Table of Contents tree flattening.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use gpui::{Pixels, RenderImage, Task, Window, px};
use pdfium_worker::{OutlineItem, PageDimensions, RenderTicket};
use serde::{Deserialize, Serialize};
use util::ResultExt as _;

/// Width of the PDF sidebar when open.
pub const SIDEBAR_WIDTH: Pixels = px(196.);

/// Maximum logical dimensions of one page thumbnail preview.
pub const THUMBNAIL_MAX_WIDTH: f32 = 148.;
pub const THUMBNAIL_MAX_HEIGHT: f32 = 176.;

/// Upper bound on GPU memory spent on cached sidebar thumbnails.
const THUMBNAIL_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Active view shown inside the PDF sidebar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidebarTab {
    #[default]
    Thumbnails,
    Outline,
}

/// Computes the logical `(width, height)` for a page thumbnail preserving aspect ratio.
pub fn thumbnail_display_size(dimensions: PageDimensions) -> (f32, f32) {
    let width = dimensions.width.max(1.);
    let height = dimensions.height.max(1.);
    let scale = (THUMBNAIL_MAX_WIDTH / width).min(THUMBNAIL_MAX_HEIGHT / height);
    ((width * scale).max(24.), (height * scale).max(24.))
}

/// Consistent paper-slot height across a document's thumbnails so `uniform_list`
/// stays compact for widescreen slide decks while fitting portrait pages too.
pub fn thumbnail_box_height(pages: &[PageDimensions]) -> f32 {
    pages
        .iter()
        .map(|dimensions| thumbnail_display_size(*dimensions).1)
        .fold(0.0_f32, f32::max)
        .clamp(64., THUMBNAIL_MAX_HEIGHT)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ThumbnailKey {
    pub generation: u64,
    pub page_index: usize,
    pub width: u32,
    pub height: u32,
}

pub(crate) struct CachedThumbnail {
    pub image: Arc<RenderImage>,
    pub width: u32,
    pub height: u32,
    pub last_used: u64,
}

pub(crate) struct PendingThumbnail {
    pub _ticket: RenderTicket,
    pub _task: Task<()>,
}

#[derive(Default)]
pub(crate) struct ThumbnailCache {
    pub tiles: HashMap<ThumbnailKey, CachedThumbnail>,
    pub pending: HashMap<ThumbnailKey, PendingThumbnail>,
    pub failed: HashSet<ThumbnailKey>,
    pub frame: u64,
}

impl ThumbnailCache {
    fn bytes(&self) -> usize {
        self.tiles
            .values()
            .map(|tile| tile.width as usize * tile.height as usize * 4)
            .sum()
    }

    pub fn clear(&mut self, window: &mut Window) {
        for (_, tile) in self.tiles.drain() {
            window.drop_image(tile.image).log_err();
        }
        self.pending.clear();
        self.failed.clear();
    }

    /// Returns the exact cached thumbnail for `key`, or any older generation's
    /// thumbnail for the same page as a flicker-free placeholder during reload.
    pub fn image_for_page(&mut self, key: ThumbnailKey) -> Option<Arc<RenderImage>> {
        if let Some(cached) = self.tiles.get_mut(&key) {
            cached.last_used = self.frame;
            return Some(cached.image.clone());
        }
        let fallback_key = self
            .tiles
            .keys()
            .copied()
            .filter(|candidate| candidate.page_index == key.page_index)
            .max_by_key(|candidate| candidate.generation)?;
        let cached = self.tiles.get_mut(&fallback_key)?;
        cached.last_used = self.frame;
        Some(cached.image.clone())
    }

    pub fn evict(&mut self, window: &mut Window) {
        let mut bytes = self.bytes();
        if bytes <= THUMBNAIL_CACHE_BYTES {
            return;
        }
        let mut candidates: Vec<_> = self
            .tiles
            .iter()
            .filter(|(_, tile)| tile.last_used < self.frame)
            .map(|(key, tile)| (tile.last_used, *key))
            .collect();
        candidates.sort_unstable_by_key(|(last_used, _)| *last_used);
        for (_, key) in candidates {
            if bytes <= THUMBNAIL_CACHE_BYTES {
                break;
            }
            if let Some(tile) = self.tiles.remove(&key) {
                bytes -= tile.width as usize * tile.height as usize * 4;
                window.drop_image(tile.image).log_err();
            }
        }
    }
}

/// One visible row in the flattened Table of Contents tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatOutlineRow {
    /// Stable pre-order identifier across expand/collapse operations.
    pub node_id: usize,
    pub title: String,
    pub page_index: Option<usize>,
    pub depth: usize,
    pub has_children: bool,
    pub is_expanded: bool,
}

/// Flattens `items` into visible rows, hiding descendants of any node in `collapsed`.
pub fn flatten_outline(items: &[OutlineItem], collapsed: &HashSet<usize>) -> Vec<FlatOutlineRow> {
    let mut rows = Vec::new();
    let mut next_id = 0usize;
    flatten_recursive(items, 0, collapsed, true, &mut next_id, &mut rows);
    rows
}

fn flatten_recursive(
    items: &[OutlineItem],
    depth: usize,
    collapsed: &HashSet<usize>,
    visible: bool,
    next_id: &mut usize,
    rows: &mut Vec<FlatOutlineRow>,
) {
    for item in items {
        let node_id = *next_id;
        *next_id += 1;
        let has_children = !item.children.is_empty();
        let is_expanded = has_children && !collapsed.contains(&node_id);

        if visible {
            rows.push(FlatOutlineRow {
                node_id,
                title: item.title.clone(),
                page_index: item.page_index,
                depth,
                has_children,
                is_expanded,
            });
        }

        // Always walk children to keep `node_id` assignments stable even when a
        // preceding branch is collapsed.
        flatten_recursive(
            &item.children,
            depth + 1,
            collapsed,
            visible && is_expanded,
            next_id,
            rows,
        );
    }
}

/// Returns the row index of the latest visible outline entry at or before `current_page`.
pub fn active_outline_row(rows: &[FlatOutlineRow], current_page: usize) -> Option<usize> {
    let mut active = None;
    for (index, row) in rows.iter().enumerate() {
        if let Some(page) = row.page_index
            && page <= current_page
        {
            active = Some(index);
        }
    }
    active
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thumbnail_size_fits_portrait_and_landscape_slides() {
        let (w, h) = thumbnail_display_size(PageDimensions::new(612., 792.));
        assert!((w - 136.).abs() < 0.5);
        assert!((h - 176.).abs() < 0.5);

        // 16:9 presentation slide (960 x 540 pt)
        let (w, h) = thumbnail_display_size(PageDimensions::new(960., 540.));
        assert!((w - 148.).abs() < 0.5);
        assert!((h - 83.25).abs() < 0.5);

        let slide_box = thumbnail_box_height(&[PageDimensions::new(960., 540.)]);
        assert!((slide_box - 83.25).abs() < 0.5);
    }

    #[test]
    fn flatten_outline_preserves_stable_ids_when_collapsing() {
        let items = vec![
            OutlineItem {
                title: "Chapter 1".into(),
                page_index: Some(0),
                children: vec![
                    OutlineItem {
                        title: "Section 1.1".into(),
                        page_index: Some(1),
                        children: vec![],
                    },
                    OutlineItem {
                        title: "Section 1.2".into(),
                        page_index: Some(2),
                        children: vec![],
                    },
                ],
            },
            OutlineItem {
                title: "Chapter 2".into(),
                page_index: Some(4),
                children: vec![],
            },
        ];

        let expanded = flatten_outline(&items, &HashSet::new());
        assert_eq!(expanded.len(), 4);
        assert_eq!(expanded[0].node_id, 0);
        assert_eq!(expanded[3].node_id, 3);
        assert_eq!(expanded[3].title, "Chapter 2");
        assert_eq!(active_outline_row(&expanded, 0), Some(0));
        assert_eq!(active_outline_row(&expanded, 3), Some(2));
        assert_eq!(active_outline_row(&expanded, 4), Some(3));

        let collapsed = HashSet::from([0usize]);
        let rows = flatten_outline(&items, &collapsed);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].title, "Chapter 1");
        assert!(!rows[0].is_expanded);
        assert_eq!(rows[1].title, "Chapter 2");
        assert_eq!(rows[1].node_id, 3);
    }
}
