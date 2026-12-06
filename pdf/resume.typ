// Одностраничное резюме. У проектов с resume: true есть приоритет.
#import "common.typ": *

#show: setup.with(title: "Resume")
#set page(margin: (x: 2cm, y: 1.8cm), footer: none)
#set text(size: 11pt, fill: black)
#set par(leading: 0.68em, spacing: 0.6em)
#show heading.where(level: 1): it => block(
  above: 18pt, below: 10pt, sticky: true,
  text(size: 13pt, weight: 500, it.body),
)

#text(size: 23pt, weight: 500, person.name)
#v(1pt)
#person.at("resume_title", default: person.role)

#let picked = projects.filter(p => p.at("resume", default: false))
#let selected = if picked.len() > 0 { picked } else { projects }

#if data.education.len() > 0 [
  = Education
  #for e in data.education [
    #e.university, #e.period \
    #e.faculty \
    #e.program, #e.track (#e.course)
  ]
]

#if selected.len() > 0 [
  = Selected projects
  #for p in selected {
    block(breakable: false, above: 0pt, below: 20pt, {
      text(size: 11.5pt, p.at("resume_name", default: p.title))
      if p.at("event", default: none) != none {
        v(4pt)
        text(size: 9.5pt, p.event)
      }
      par(p.at("resume_summary", default: p.summary))
      let stack = p.at("stack", default: ())
      if stack.len() > 0 { text(size: 9.5pt, stack.join(", ")) }
    })
  }
]

#if data.skills.len() > 0 [
  = Technical skills
  #for s in data.skills {
    block(above: 0pt, below: 3pt, [#(s.group + ":") #s.items.join(", ")])
  }
]

#v(10pt)
#let project-list = full-url("/projects/")
Full project descriptions: #link(project-list, underline(site-short + "/projects/"))
